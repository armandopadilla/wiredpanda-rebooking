"""A gate agent's shift: one long conversation, passenger after passenger (chapter 6).

The Hub Shutdown benchmark gives each case a fresh conversation, so the context never grows and
compaction never runs. A real shift is the opposite: a gate agent keeps typing into the same chat
while the queue moves, and every booking looked up stays in the conversation. This runs that shift
twice, without and with compaction (agent/context.py), and records for each passenger:

- whether it was handled correctly (the same Hub Shutdown grader, right after their turn, and again
  at the end of the shift in case a later turn undid it)
- the tokens that turn cost, counting every model call, the summarizer's too
- how big the context was on the turn's last model call (what the model had to read)

It isn't part of the benchmark and doesn't change it: only dev-split cases, never test or holdout,
and its numbers are this experiment's, not a scoreboard row.

Benchmark cases set the seats on particular flights, and grading reads the bookings at the end. So
a shift can only combine cases that don't touch the same flights: otherwise one passenger's
rebooking could take another's seat. shift_cases() picks those, in the benchmark's own order.

Start the API first (uvicorn api.main:app), load .env, then:

    python -m evals.shift --compaction off --limit 5       # a smoke test
    python -m evals.shift --compaction off --price-in 2 --price-out 10
    python -m evals.shift --compaction on  --price-in 2 --price-out 10

Results go to evals/results/<time>-shift-<off|on>/: shift.jsonl (one line per passenger) and
summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages.utils import count_tokens_approximately

from benchmarks.hub_shutdown.grade import fetch_states, grade_case, load_cases
from evals.hub_shutdown import _final_answer

RESULTS = Path(__file__).parent / "results"


def case_flights(case: dict) -> set[str]:
    """Every flight a case's setup or labels touch."""
    flights = set((case.get("setup") or {}).get("seats", {}))
    for b in case["bookings"]:
        flights |= set(b.get("acceptable_flights") or [])
        flights.add(b["cancelled_flight"])
    return flights - {None, ""}


def shift_cases(split: str = "dev", limit: int | None = None) -> list[dict]:
    """Cases that can share one airline: no two touch the same flight. Never test or holdout."""
    if split != "dev":
        raise ValueError("A shift runs on the dev split only; test and holdout stay for the benchmark.")
    chosen, used = [], set()
    for case in load_cases(split=split):
        flights = case_flights(case)
        if not flights & used:
            chosen.append(case)
            used |= flights
    return chosen[:limit] if limit else chosen


def prepare_shift(api, cases: list[dict]) -> None:
    """Reset the airline once, then apply every case's seats together (they don't overlap)."""
    api.post("/admin/reset").raise_for_status()
    seats = {}
    for case in cases:
        seats.update((case.get("setup") or {}).get("seats", {}))
    if seats:
        api.post("/admin/setup", json={"seats": seats}).raise_for_status()


def desk_message(case: dict) -> str:
    """What the gate agent types. A passenger's words are quoted, so the agent can quote them back
    when it changes their booking; a gate agent's own instruction is passed as it is."""
    if case["requester"]["role"] == "gate_agent":
        return case["request"]
    pnrs = ", ".join(b["pnr"] for b in case["bookings"])
    return f'Next at the desk, booking {pnrs}. The passenger says: "{case["request"]}"'


def _turn_messages(messages: list, text: str) -> list:
    """The messages of the turn that started with `text` (the last human message with that text)."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if getattr(m, "type", "") == "human" and m.content == text:
            return messages[i:]
    return []


def _summaries(messages: list) -> int:
    return sum(1 for m in messages if (getattr(m, "additional_kwargs", None) or {}).get("lc_source") == "summarization")


def _new_summary(messages: list, text: str, before: int) -> dict | None:
    """If this turn added a summary: its text, and how many messages it kept (from it to this turn's request)."""
    idx = [i for i, m in enumerate(messages) if (getattr(m, "additional_kwargs", None) or {}).get("lc_source") == "summarization"]
    if len(idx) <= before:
        return None
    start = next((i for i in range(len(messages) - 1, -1, -1)
                  if getattr(messages[i], "type", "") == "human" and messages[i].content == text), len(messages))
    return {"text": messages[idx[-1]].content, "messages_kept": start - idx[-1]}


def run_shift(agent, api, cases: list[dict], max_turns: int | None = None) -> list[dict]:
    """The shift itself: one conversation, one turn per passenger, graded as it goes."""
    from agent.agent import MAX_TURNS, ask
    from agent.api_client import Caller

    prepare_shift(api, cases)
    caller = Caller(conversation_id=f"shift-{uuid.uuid4()}")  # the gate agent's chat session
    history, rows = None, []
    for position, case in enumerate(cases, start=1):
        text = desk_message(case)
        started, error = time.perf_counter(), None
        with get_usage_metadata_callback() as usage:  # every model call in this turn, the summarizer's too
            try:
                state = ask(agent, text, max_turns=max_turns or MAX_TURNS, history=history, caller=caller)
                history = state["messages"]
            except Exception as e:  # a crashed turn fails this passenger; the shift goes on
                error, state = f"{type(e).__name__}: {e}", {"messages": history or []}
        turn = _turn_messages(state["messages"], text)
        last_ai = next((m for m in reversed(turn) if getattr(m, "type", "") == "ai"), None)
        grade = grade_case(case, fetch_states(api, case))
        tools = [c["name"] for m in turn if getattr(m, "type", "") == "ai" for c in (getattr(m, "tool_calls", None) or [])]
        rows.append({
            "position": position, "case_id": case["id"], "category": case["category"],
            "passed": grade["passed"], "failures": grade["failures"], "error": error,
            "input_tokens": sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values()),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values()),
            "context_tokens": ((getattr(last_ai, "usage_metadata", None) or {}).get("input_tokens", 0)),
            "messages_in_conversation": len(state["messages"]),
            # What the summarizer compares with its trigger: the stored conversation, estimated at about
            # 4 characters a token. Clearing old tool results only trims what is sent, not what is stored,
            # and the system prompt and tool definitions aren't stored, so this differs from context_tokens.
            "conversation_tokens_estimate": count_tokens_approximately(state["messages"]),
            "summaries_so_far": _summaries(state["messages"]),
            "latency_s": round(time.perf_counter() - started, 2),
            "tools_called": tools,  # in order, so a failure shows whether the agent tried at all
            "answer": _final_answer({"messages": turn}) if turn else "",
            # the summary this turn made, if any, so you can read what it kept (None on most turns)
            "summary": _new_summary(state["messages"], text, rows[-1]["summaries_so_far"] if rows else 0),
        })
    for row, case in zip(rows, cases):  # still right at the end of the shift?
        row["passed_at_end"] = grade_case(case, fetch_states(api, case))["passed"]
    return rows


def summarize_shift(rows: list[dict], prices: dict | None = None) -> dict:
    n = len(rows)
    half = n // 2
    tokens_in = sum(r["input_tokens"] for r in rows)
    tokens_out = sum(r["output_tokens"] for r in rows)
    out = {
        "passengers": n,
        "passed": sum(r["passed"] for r in rows),
        "passed_at_end": sum(r["passed_at_end"] for r in rows),
        "first_half_passed": sum(r["passed"] for r in rows[:half]), "first_half": half,
        "second_half_passed": sum(r["passed"] for r in rows[half:]), "second_half": n - half,
        "first_failure_at": next((r["position"] for r in rows if not r["passed"]), None),
        "input_tokens": tokens_in, "output_tokens": tokens_out,
        "tokens_per_passenger": round((tokens_in + tokens_out) / n) if n else 0,
        "largest_context_tokens": max((r["context_tokens"] for r in rows), default=0),
        "summaries": rows[-1]["summaries_so_far"] if rows else 0,
        "errors": sum(1 for r in rows if r["error"]),
    }
    out["cost"] = round((tokens_in * prices["input"] + tokens_out * prices["output"]) / 1_000_000, 4) if prices else None
    return out


def print_shift(rows: list[dict], summary: dict, label: str) -> None:
    print(f"\nShift with compaction {label}: {summary['passengers']} passengers")
    print(" #  case     category               pass  end   tokens  context  stored~  summaries")
    for r in rows:
        print(f"{r['position']:>2}  {r['case_id']:<8} {r['category']:<22} {'yes' if r['passed'] else 'NO ':<5} "
              f"{'yes' if r['passed_at_end'] else 'NO ':<5} {r['input_tokens'] + r['output_tokens']:>7} "
              f"{r['context_tokens']:>8} {r.get('conversation_tokens_estimate', 0):>8} {r['summaries_so_far']:>9}" + (f"   {r['error']}" if r["error"] else ""))
    for r in rows:
        if not r["passed"]:
            print(f"\n{r['case_id']} failed ({'; '.join(r['failures'])}). Tools: {', '.join(r.get('tools_called') or []) or 'none'}.")
            print("  Agent said: " + (r.get("answer") or "(nothing)")[:300].replace("\n", " "))
    for r in rows:
        if r.get("summary"):
            print(f"\nSummary made at passenger {r['position']} ({r['case_id']}), keeping {r['summary']['messages_kept']} "
                  "messages; its text is in shift.jsonl")
    s = summary
    print(f"\nPassed {s['passed']}/{s['passengers']} (still right at the end: {s['passed_at_end']}); "
          f"first half {s['first_half_passed']}/{s['first_half']}, second half {s['second_half_passed']}/{s['second_half']}")
    print(f"Tokens per passenger {s['tokens_per_passenger']}, largest context {s['largest_context_tokens']}, "
          f"summaries {s['summaries']}" + (f", cost ${s['cost']}" if s["cost"] is not None else ""))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--compaction", choices=["off", "on"], required=True)
    p.add_argument("--limit", type=int, help="only the first N passengers of the shift")
    p.add_argument("--trigger", type=int, default=30_000,
                   help="summarize when the stored conversation passes this many tokens (estimated); default 30000")
    p.add_argument("--price-in", type=float, help="$ per 1M input tokens, from Bedrock's pricing page")
    p.add_argument("--price-out", type=float, help="$ per 1M output tokens, from Bedrock's pricing page")
    args = p.parse_args(argv)

    from agent import api_client
    from agent.agent import build_agent
    api = api_client.http()  # WIREDPANDA_API_URL, or the local API (agent/config.py)
    cases = shift_cases(limit=args.limit)
    on = args.compaction == "on"
    agent = build_agent(compaction=True, trigger_tokens=args.trigger) if on else build_agent()
    rows = run_shift(agent, api, cases)
    prices = {"input": args.price_in, "output": args.price_out} if args.price_in and args.price_out else None
    summary = summarize_shift(rows, prices)

    out = RESULTS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-shift-{args.compaction}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shift.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps({**summary, "compaction": args.compaction,
                                                  "trigger_tokens": args.trigger if on else None,
                                                  "cases": [c["id"] for c in cases]}, indent=2))
    print_shift(rows, summary, args.compaction)
    print(f"Saved in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
