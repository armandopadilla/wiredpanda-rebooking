"""Retries: a brief outage is tried again; a refusal is not.

The fault injector makes API calls answer 503 (temporarily unavailable). The tool raises
TransientAPIError, and ToolRetryMiddleware tries again with a growing wait. A permanent error
(an unknown booking) comes back as data on the first try, for the model to explain.
No model is called: a fake one asks for the tool, so you can watch the retries alone.
Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch05_tools.step2_retries
"""

import time

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agent import api_client
from agent.agent import retry_middleware
from agent.tools import get_reservation


SEED = 1  # with this seed the first call fails and the second succeeds


class ToolAsker(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # the fake model ignores the tool definitions
        return self


def one_lookup(pnr: str, retry_delay: float = 0.5) -> tuple[str, float]:
    model = ToolAsker(messages=iter([
        AIMessage("", tool_calls=[{"name": "get_reservation", "args": {"pnr": pnr}, "id": "call-1"}]),
        AIMessage("(done)"),
    ]))
    agent = create_agent(model, tools=[get_reservation], middleware=[retry_middleware(retry_delay)])
    start = time.perf_counter()
    state = agent.invoke({"messages": [{"role": "user", "content": f"Look up {pnr}"}]})
    tool_message = next(m for m in state["messages"] if m.type == "tool")
    return str(tool_message.content), time.perf_counter() - start


def main() -> None:
    api = api_client.http()
    api.post("/admin/reset").raise_for_status()

    print("1. A booking that doesn't exist: a permanent error, answered once")
    content, took = one_lookup("ZZZZZZ")
    print(f"   {took:.2f}s  {content[:120]}")

    print("2. Half of all calls fail: a retry usually gets through, and the model never knows")
    api.post("/admin/faults", json={"error_rate": 0.5, "seed": SEED}).raise_for_status()
    try:
        content, took = one_lookup("4FKYHL")
    finally:
        api.post("/admin/faults", json={}).raise_for_status()  # turn the faults off again
    print(f"   {took:.2f}s  {content[:120]}")

    print("3. Every call fails: tried 3 times (1 + 2 retries), then reported to the model")
    api.post("/admin/faults", json={"error_rate": 1.0}).raise_for_status()
    try:
        content, took = one_lookup("4FKYHL")
    finally:
        api.post("/admin/faults", json={}).raise_for_status()
    print(f"   {took:.2f}s  {content[:160]}")


if __name__ == "__main__":
    main()
