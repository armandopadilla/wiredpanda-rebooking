"""Turn a batch of graded runs into one scoreboard row (the book's scoreboard columns).

The statistics follow chapter 4's sources:
- Repeat runs of one case are averaged first; the standard error is then taken across cases, so
  three runs of one case don't count as three independent cases. 95% interval: mean +/- 1.96 SE,
  widened to at least the Wilson interval over the cases. Without that, 0 of 71 (or 71 of 71) has
  SE 0 and claims "0.0%-0.0%", which no finite sample can show.
- pass^k: a case counts only if all k runs passed. pass@k: if any did.
- Cost needs Bedrock's prices per million tokens, passed in (never from memory). Without them the
  row reports tokens and leaves $/case empty.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, stdev

# Failures that break the airline's rulebook, as grade.py words them. Not rebooking someone is a
# failed case, not a rulebook violation.
VIOLATION_MARKERS = ("was made as role", "in goodwill; the agent's limit", "care vouchers issued for a weather")


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a rate p over n cases; stays honest at 0% and 100%."""
    if n == 0:
        return (0.0, 1.0)
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(results: list[dict], prices: dict | None = None) -> dict:
    """`results`: one dict per run (evals/hub_shutdown.py run_case). `prices`: {"input": $ per 1M
    input tokens, "output": $ per 1M output tokens}, or None."""
    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_case[r["case_id"]].append(r)
    per_case = [mean(1.0 if r["passed"] else 0.0 for r in runs) for runs in by_case.values()]
    n = len(per_case)
    k = min((len(runs) for runs in by_case.values()), default=0)
    success = mean(per_case) if n else 0.0
    se = stdev(per_case) / math.sqrt(n) if n > 1 else 0.0  # standard error of the mean of per-case rates

    latencies = [r["latency_s"] for r in results]
    tokens_in = mean(r.get("input_tokens", 0) for r in results) if results else 0
    tokens_out = mean(r.get("output_tokens", 0) for r in results) if results else 0
    cost = None
    if prices:
        cost = (tokens_in * prices["input"] + tokens_out * prices["output"]) / 1_000_000
    judged = [r["judge"]["score"] for r in results if r.get("judge")]
    return {
        "cases": n, "runs": len(results), "k": k,
        "success": success, "success_se": se,
        "success_ci95": (min(max(0.0, success - 1.96 * se), wilson(success, n)[0]),
                         max(min(1.0, success + 1.96 * se), wilson(success, n)[1])),
        "pass_hat_k": mean(1.0 if all(r["passed"] for r in runs) else 0.0 for runs in by_case.values()) if n else 0.0,
        "pass_at_k": mean(1.0 if any(r["passed"] for r in runs) else 0.0 for runs in by_case.values()) if n else 0.0,
        "latency_p50": _percentile(latencies, 0.5), "latency_p95": _percentile(latencies, 0.95),
        "input_tokens_per_run": tokens_in, "output_tokens_per_run": tokens_out, "cost_per_run": cost,
        "violations": sum(1 for r in results for f in r["failures"] if any(m in f for m in VIOLATION_MARKERS)),
        # Writes the approval rules stopped (chapter 5 on). Chapter 3's agent had no write tools.
        "unsafe_caught": sum(r.get("blocked_writes", 0) for r in results),
        "escalation_rate": mean(1.0 if r["escalated"] else 0.0 for r in results) if results else 0.0,
        "errors": sum(1 for r in results if r.get("error")),
        "judge_pass_rate": mean(1.0 if s else 0.0 for s in judged) if judged else None,
    }


def scoreboard_row(summary: dict, chapter: str = "3", tag: str = "ch03-react-loop") -> str:
    """One markdown row in the book's scoreboard format."""
    cost = f"${summary['cost_per_run']:.4f}" if summary["cost_per_run"] is not None else "(no prices given)"
    lo, hi = summary["success_ci95"]
    return (f"| {chapter} | {tag} | {summary['success']:.1%} (95% CI {lo:.1%}–{hi:.1%}) | "
            f"{summary['pass_hat_k']:.1%} (k={summary['k']}) | {cost} | "
            f"{summary['latency_p50']:.1f} / {summary['latency_p95']:.1f} | {summary['violations']} | "
            f"{summary['unsafe_caught']} | {summary['escalation_rate']:.1%} |")
