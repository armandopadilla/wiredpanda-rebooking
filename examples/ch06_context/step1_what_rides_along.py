"""What the model reads on every call, and what one tool result adds.

Everything here is an estimate from LangChain's approximate token counter (about 4 characters per
token), good enough to compare sizes. Real counts come back from Bedrock on every response
(usage_metadata), and evals/shift.py records those.
Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch06_context.step1_what_rides_along
"""

import json

from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent import api_client
from agent.context import slim_flights
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS


def tokens(text: str) -> int:
    return count_tokens_approximately([SystemMessage(text)])


def main() -> dict:
    api = api_client.http()
    api.post("/admin/reset").raise_for_status()
    search = api.get("/flights/search", params={"origin": "DEN", "destination": "PHX",
                                                "after": "2027-01-15T18:00:00Z"}).json()
    sizes = {
        "system prompt (with the rulebook)": tokens(SYSTEM_PROMPT),
        "8 tool definitions": tokens(json.dumps([convert_to_openai_tool(t) for t in TOOLS])),
        "one booking (get_reservation, PDLFAM)": tokens(json.dumps(api.get("/reservations/PDLFAM").json())),
        "one flight search, as the API sends it": tokens(json.dumps(search)),
        "the same search, slimmed": tokens(json.dumps(slim_flights(search))),
    }
    print("Every call:")
    for name in list(sizes)[:2]:
        print(f"  {name:42} ~{sizes[name]:>5} tokens")
    print("Each time a tool runs:")
    for name in list(sizes)[2:]:
        print(f"  {name:42} ~{sizes[name]:>5} tokens")
    return sizes


if __name__ == "__main__":
    main()
