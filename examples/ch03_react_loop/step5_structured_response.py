"""A structured response: the agent's answer as data our code can use, not just text.

Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch03_react_loop.step5_structured_response
"""

from typing import Literal

from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field

from agent.agent import ask, build_agent


class ReservationStatus(BaseModel):
    pnr: str
    passengers: int = Field(description="How many people are on the booking")
    disrupted: bool = Field(description="True if any flight on the booking is cancelled")
    next_step: Literal["nothing_needed", "needs_rebooking", "ask_user"]


def main(agent, question: str) -> ReservationStatus | None:
    state = ask(agent, question)
    return state.get("structured_response")  # missing if the model refused or gave up


if __name__ == "__main__":
    agent = build_agent(response_format=ToolStrategy(ReservationStatus))
    print(main(agent, "Check reservation PSHAH2."))
