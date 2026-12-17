"""Run the chapter 3 agent on one Hub Shutdown case and grade what it did.

Start the API first (uvicorn api.main:app) and load .env, then:
Run: python -m examples.ch04_evals_quality_i.step2_one_case HSB-002
"""

import sys

from agent import config
from agent.agent import build_agent
from evals.hub_shutdown import run_case, select_cases


def main(agent, api, case_id: str) -> dict:
    case = select_cases(ids=[case_id])[0]
    result = run_case(agent, api, case)
    print(f"{case_id} ({case['category']}): {'pass' if result['passed'] else 'fail'}")
    for f in result["failures"]:
        print(f"  - {f}")
    print(f"What it changed: {result['actions'] or 'nothing'}")
    print(f"What it said: {result['answer']}")
    return result


if __name__ == "__main__":
    main(build_agent(), config.api_url(), sys.argv[1] if len(sys.argv) > 1 else "HSB-002")
