"""Measure the agent on the Hub Shutdown benchmark and write its scoreboard row.

Start the API first (uvicorn api.main:app), load .env, then:

    python -m evals.run --split dev --limit 3            # a cheap smoke test: 3 cases, 1 run each, no judge
    python -m evals.run --split test --repetitions 3 --judge --langsmith
                                                          # the first scoreboard row, recorded in LangSmith

Cases run one at a time: every case resets the same API. Results go to evals/results/<run>/:
runs.jsonl (one line per run), summary.json and row.md (the scoreboard row).

--langsmith uploads the benchmark as a dataset once (hub-shutdown-v1, with its dev, test and holdout
splits), then runs LangSmith's evaluate() so the experiment, every trace and both scores can be
reviewed in LangSmith. It needs LANGSMITH_API_KEY. Without it, the run is local only.
Never tune on the holdout split: the command refuses it unless you pass --holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from evals.hub_shutdown import run_case, select_cases
from evals.scoreboard import scoreboard_row, summarize

DATASET = "hub-shutdown-v1"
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


def run_langsmith(agent, api, cases, repetitions, judge, split, client=None) -> list[dict]:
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
                    num_repetitions=repetitions, max_concurrency=0, experiment_prefix=f"ch03-agent-{split}",
                    metadata={"agent": "chapter 3 ReAct agent", "split": split, "repetitions": repetitions})
    return results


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
    args = p.parse_args(argv)
    if args.split == "holdout" and not args.holdout:
        print("The holdout split is for the end of a volume only. Pass --holdout if you mean it.", file=sys.stderr)
        return 2

    cases = select_cases(args.split, args.limit, args.case)
    if agent is None:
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
        results = run_langsmith(agent, api, cases, args.repetitions, judge, args.split, client=client)
    else:
        results = run_local(agent, api, cases, args.repetitions, judge)

    prices = {"input": args.price_in, "output": args.price_out} if args.price_in and args.price_out else None
    summary = summarize(results, prices)
    out = RESULTS / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (out / "summary.json").write_text(json.dumps({**summary, "split": args.split, "cases": len(cases)}, indent=2))
    row = scoreboard_row(summary)
    (out / "row.md").write_text(row + "\n")
    print(f"\nSuccess {summary['success']:.1%} (95% CI {summary['success_ci95'][0]:.1%}–{summary['success_ci95'][1]:.1%}),"
          f" pass^{summary['k']} {summary['pass_hat_k']:.1%}, errors {summary['errors']}")
    if summary["judge_pass_rate"] is not None:
        print(f"Judge: {summary['judge_pass_rate']:.1%} of replies communicated clearly")
    print(f"Scoreboard row:\n{row}\nSaved in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
