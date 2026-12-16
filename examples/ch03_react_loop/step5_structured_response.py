"""A structured response: the agent's answer as data our code can use, not just text.

ProviderStrategy asks Bedrock for its native structured output: the final reply must match the
schema. ToolStrategy, the other option, forces a tool call for the answer, and Claude Sonnet 5.5
on Bedrock rejects forced tool calls (its thinking can't be turned off), so it fails before the
first request. tests/test_ch03_agent.py shows both.

Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch03_react_loop.step5_structured_response
"""

from typing import Literal

from langchain.agents.structured_output import ProviderStrategy
from pydantic import BaseModel, Field

from agent.agent import ask, build_agent


class ReservationStatus(BaseModel):
    pnr: str
    passengers: int = Field(description="How many people are on the booking")
    disrupted: bool = Field(description="True if any flight on the booking is cancelled")
    next_step: Literal["nothing_needed", "needs_rebooking", "ask_user"]


def main(agent, question: str) -> ReservationStatus:
    state = ask(agent, question)
    return state.get("structured_response")


if __name__ == "__main__":
    agent = build_agent(response_format=ProviderStrategy(ReservationStatus))
    print(main(agent, "Check reservation PSHAH2."))
