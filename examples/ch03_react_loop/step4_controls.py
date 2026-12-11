"""Controls: ways a run ends besides the model's final answer.

A return_direct tool ends the run with its own output, and two limits stop a loop that won't.
Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch03_react_loop.step4_controls
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.tools import tool

from agent.prompts import SYSTEM_PROMPT
from agent.tools import get_reservation, http


@tool(return_direct=True)
def get_flight_status(flight_id: str) -> str:
    """Current status of one flight, e.g. WPD1132-2027-01-15. The result goes straight to the user."""
    f = http().get(f"/flights/{flight_id}").json()
    if "error" in f:
        return f["error"]["message"]
    return f"{f['flight_number']} {f['origin']}-{f['destination']}, {f['scheduled_departure']}: {f['status']}"


def build_controlled_agent(model):
    return create_agent(
        model,
        tools=[get_reservation, get_flight_status],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(tool_name="get_reservation", run_limit=3),  # extra calls are blocked
            ModelCallLimitMiddleware(run_limit=4, exit_behavior="end"),  # the run ends quietly
        ],
    )


def main(agent, question: str) -> str:
    # No recursion_limit: every middleware hook is a graph step too, so counting steps no longer
    # counts turns. ModelCallLimitMiddleware counts model calls directly.
    state = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return state["messages"][-1].content  # for get_flight_status: the tool's own line


if __name__ == "__main__":
    from agent.model import make_model
    print(main(build_controlled_agent(make_model()), "What's the status of flight WPD1132-2027-01-15?"))
