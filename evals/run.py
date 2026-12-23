"""Measure the agent on the Hub Shutdown benchmark and write its scoreboard row.

Start the API first (uvicorn api.main:app), load .env, then:

    python -m evals.run --split dev --limit 3            # a cheap smoke test: 3 cases, 1 run each, no judge
    python -m evals.run --split test --repetitions 3 --judge --langsmith
                                                          # the first scoreboard row, recorded in LangSmith
    python -m evals.run --mcp --split dev --limit 3      # chapter 7: the same agent, tools from the MCP server
                                                          # (start it first: python -m mcp_server)

Cases run one at a time: every case resets the same API. Results go to evals/results/<run>/:
runs.jsonl (one line per run), summary.json and row.md (the scoreboard row, with the eval-set version,
cases, models and date it was measured with). The version is the cases file that was graded:
benchmarks/hub_shutdown/cases.yaml's own version number, whether it's frozen, and a fingerprint
(sha256) of the file, so a row can always be matched to the exact labels behind it. The LangSmith
dataset is an upload of that same file; the grading uses the local file.

--langsmith uploads the benchmark as a dataset once (hub-shutdown-v1, with its dev, test and holdout
splits), then runs LangSmith's evaluate() so the experiment, every trace and both scores can be
reviewed in LangSmith. It needs LANGSMITH_API_KEY. Without it, the run is local only.
Never tune on the holdout split: the command refuses it unless you pass --holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.hub_shutdown.grade import CASES_FILE
from evals.hub_shutdown import run_case, select_cases
from evals.scoreboard import scoreboard_row, summarize

DATASET = "hub-shutdown-v1"


def benchmark_version(path: Path = CASES_FILE) -> dict:
    """Which labels a run was graded against: the file's version, whether it's frozen, its sha256."""
    import yaml
    raw = path.read_bytes()
    head = yaml.safe_load(raw)
    return {"benchmark": "Hub Shutdown", "version": head.get("version"), "frozen": bool(head.get("frozen")),
            "cases_sha256": hashlib.sha256(raw).hexdigest()}


def describe_run(bench: dict, split: str, n_cases: int, k: int, agent_model: str, judge_model: str | None,
                 when: datetime) -> str:
    """The line printed under a scoreboard row: what the numbers were measured on."""
    frozen = "frozen" if bench["frozen"] else "NOT frozen"
    judge = f", judge {judge_model}" if judge_model else ""
    return (f"{bench['benchmark']} benchmark v{bench['version']} ({frozen}; cases.yaml sha256 "
            f"{bench['cases_sha256'][:12]}), {split} split: {n_cases} cases x {k} runs. Agent {agent_model}{judge}. "
            f"{when:%Y-%m-%d}.")
RESULTS = Path(__file__).resolve().parent / "results"


def to_example(case: dict) -> dict:
    """A benchmark case as a LangSmith example: the label is the reference, never shown to the agent."""
    label = {k: case[k] for k in ("bookings", "must_escalate", "compensation_limit_per_passenger", "care") if k in case}
    return {"inputs": {"case_id": case["id"], "request": case["request"]}, "reference_outputs": label,
            "metadata": {"category": case["category"], "day": case["day"]}, "split": case["split"]}


def ensure_dataset(client, cases: list[dict]) -> None:
    """Upload the frozen benchmark once. If the dataset exists, it's left as it is."""
    if client.has_dataset(dataset_name=DATASET):
        return
    client.create_dataset(DATASET, description="WiredPanda Hub Shutdown benchmark, frozen (150 cases).")
    client.create_examples(dataset_name=DATASET, examples=[to_example(c) for c in cases])


def run_local(agent, api, cases, repetitions, judge) -> list[dict]:
    results = []
    for rep in range(repetitions):
        for case in cases:
            r = run_case(agent, api, case, judge=judge)
            r["repetition"] = rep + 1
            results.append(r)
            print(f"  {case['id']} run {rep + 1}: {'pass' if r['passed'] else 'fail'}"
                  f"{'  (' + r['error'] + ')' if r['error'] else ''}", flush=True)
    return results


def run_langsmith(agent, api, cases, repetitions, judge, split, client=None, chapter: str = "3", tag: str = "ch03-react-loop") -> list[dict]:
    from langsmith import Client

    client = client or Client()
    from benchmarks.hub_shutdown.grade import load_cases
    ensure_dataset(client, load_cases())
    by_id = {c["id"]: c for c in cases}
    results: list[dict] = []

    seen: dict[str, int] = {}

    def target(inputs: dict) -> dict:
        r = run_case(agent, api, by_id[inputs["case_id"]], judge=judge)
        seen[inputs["case_id"]] = r["repetition"] = seen.get(inputs["case_id"], 0) + 1
        results.append(r)
        return r

    def end_state(outputs: dict) -> dict:
        return {"key": "end_state", "score": int(outputs["passed"]), "comment": "; ".join(outputs["failures"]) or "passed"}

    def communication(outputs: dict) -> dict | None:
        return outputs.get("judge")

    examples = [e for e in client.list_examples(dataset_name=DATASET, splits=[split])
                if e.inputs["case_id"] in by_id]
    client.evaluate(target, data=examples, evaluators=[end_state] + ([communication] if judge else []),
                    num_repetitions=repetitions, max_concurrency=0, experiment_prefix=f"ch{int(chapter):02d}-agent-{split}",
                    metadata={"agent": f"chapter {chapter} agent ({tag})", "split": split, "repetitions": repetitions,
                              **benchmark_version()})
    return results


def mcp_problem(url: str | None = None) -> str | None:
    """Before any case runs: can we reach the MCP server, and does it accept our tokens? A server
    that isn't up would otherwise fail every case and print a 0% row that says nothing about the agent."""
    import asyncio

    from agent.mcp_client import load_tools, server_url
    from mcp_server.identity import issue_token
    url = url or server_url()
    try:
        asyncio.run(load_tools(issue_token("preflight", role="gate_agent"), url))
    except Exception as e:
        text = str(e)
        if "connect" in text.lower():
            return (f"The MCP server isn't reachable at {url}. Start it first (python -m mcp_server), "
                    "or set WIREDPANDA_MCP_URL to where it runs.")
        return (f"The MCP server at {url} refused our token ({type(e).__name__}: {text[:120]}). The server "
                "and this run must use the same signing key: run both from the app folder, with the same "
                "WIREDPANDA_VAR if you set it.")
    return None


def main(argv=None, agent=None, api=None, judge=None, client=None) -> int:
    p = argparse.ArgumentParser(description="Run the Hub Shutdown benchmark and write a scoreboard row.")
    p.add_argument("--split", default="dev", choices=["dev", "test", "holdout"])
    p.add_argument("--repetitions", type=int, default=1, help="runs per case (the scoreboard uses 3)")
    p.add_argument("--limit", type=int, help="only the first N cases of the split")
    p.add_argument("--case", action="append", help="run only this case id (repeatable)")
    p.add_argument("--judge", action="store_true", help="also grade communication with the Opus judge")
    p.add_argument("--langsmith", action="store_true", help="record the experiment in LangSmith")
    p.add_argument("--holdout", action="store_true", help="allow the holdout split (end of volume only)")
    p.add_argument("--price-in", type=float, help="$ per 1M input tokens, from Bedrock's pricing page")
    p.add_argument("--price-out", type=float, help="$ per 1M output tokens, from Bedrock's pricing page")
    p.add_argument("--chapter", default="3", help="the chapter whose agent this measures, for the row (default 3)")
    p.add_argument("--tag", default="ch03-react-loop", help="that chapter's git tag, for the row")
    p.add_argument("--mcp", action="store_true",
                   help="chapter 7: take the tools from the MCP server (python -m mcp_server), one token per case")
    args = p.parse_args(argv)
    if args.split == "holdout" and not args.holdout:
        print("The holdout split is for the end of a volume only. Pass --holdout if you mean it.", file=sys.stderr)
        return 2

    cases = select_cases(args.split, args.limit, args.case)
    if agent is None and args.mcp:
        from evals.hub_shutdown import McpAgent
        agent = McpAgent()
        if problem := mcp_problem():
            print(problem, file=sys.stderr)
            return 2
    elif agent is None:
        from agent.agent import build_agent
        agent = build_agent()
    if api is None:
        from agent import config
        api = config.api_url()
    if judge is None and args.judge:
        from evals.judge import make_judge
        judge = make_judge()
    if not args.judge:
        judge = None

    print(f"Hub Shutdown, {args.split} split: {len(cases)} cases x {args.repetitions} run(s)"
          f"{', with the judge' if judge else ''}{', in LangSmith' if args.langsmith else ''}")
    if args.langsmith:
        results = run_langsmith(agent, api, cases, args.repetitions, judge, args.split, client=client,
                                chapter=args.chapter, tag=args.tag)
    else:
        results = run_local(agent, api, cases, args.repetitions, judge)

    prices = {"input": args.price_in, "output": args.price_out} if args.price_in and args.price_out else None
    summary = summarize(results, prices)
    now = datetime.now(timezone.utc)
    out = RESULTS / f"{now:%Y%m%dT%H%M%SZ}-{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    bench = benchmark_version()
    from agent import config
    from evals.judge import judge_model_id
    models = {"agent_model": config.model_id(), "judge_model": judge_model_id() if judge else None}
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (out / "summary.json").write_text(json.dumps({**summary, "split": args.split, "cases": len(cases), **bench,
                                                  "chapter": args.chapter, "tag": args.tag,
                                                  **models, "date": f"{now:%Y-%m-%d}"}, indent=2))
    row = scoreboard_row(summary, chapter=args.chapter, tag=args.tag)
    measured = describe_run(bench, args.split, len(cases), summary["k"], models["agent_model"], models["judge_model"], now)
    (out / "row.md").write_text(row + "\n\n" + measured + "\n")
    print(f"\nSuccess {summary['success']:.1%} (95% CI {summary['success_ci95'][0]:.1%}–{summary['success_ci95'][1]:.1%}),"
          f" pass^{summary['k']} {summary['pass_hat_k']:.1%}, errors {summary['errors']}")
    if summary["judge_pass_rate"] is not None:
        print(f"Judge: {summary['judge_pass_rate']:.1%} of replies communicated clearly")
    print(f"Scoreboard row:\n{row}\n{measured}\nSaved in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
