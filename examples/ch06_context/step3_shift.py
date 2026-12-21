"""A short gate agent's shift on Bedrock, twice: without and with compaction.

The full experiment is evals/shift.py (27 passengers from the dev split). This runs the first
`passengers` of them so you can watch the context grow, and see it shrink when compaction is on.
Start the API first (uvicorn api.main:app), load .env (Bedrock), then:
Run: python -m examples.ch06_context.step3_shift
"""

from agent import api_client
from agent.agent import build_agent
from evals.shift import print_shift, run_shift, shift_cases, summarize_shift


def main(passengers: int = 8, agent_factory=build_agent, **settings) -> dict:
    api = api_client.http()
    cases = shift_cases(limit=passengers)
    results = {}
    for label, compaction in (("off", False), ("on", True)):
        rows = run_shift(agent_factory(compaction=compaction, **(settings if compaction else {})), api, cases)
        results[label] = summarize_shift(rows)
        print_shift(rows, results[label], label)
    return results


if __name__ == "__main__":
    # A low trigger, so compaction kicks in within a few passengers instead of a whole shift.
    main(trigger_tokens=8_000, keep_messages=12, clear_after_tokens=6_000)
