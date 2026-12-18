"""Confirming a write in chat: the agent proposes, the passenger says yes, then it acts.

Message 1 asks what can be done. The rebook tool needs the passenger's own words asking for it,
so the agent describes the flight and asks. Message 2 is the yes, and the agent rebooks.
The conversation is just the message list carried from one turn to the next (bible D35): no
checkpointer, nothing paused inside the graph.
Start the API first (uvicorn api.main:app), load .env (Bedrock), then:
Run: python -m examples.ch05_tools.step4_confirm_in_chat
"""

from agent import api_client
from agent.agent import ask, build_agent

PNR = "WBROOK"


def answer(state: dict) -> str:
    content = state["messages"][-1].content
    return content if isinstance(content, str) else " ".join(b.get("text", "") for b in content if isinstance(b, dict))


def rebookings() -> int:
    return len(api_client.http().get(f"/admin/state/{PNR}").json()["rebookings"])


def main(agent=None) -> list:
    agent = agent or build_agent()
    api_client.http().post("/admin/reset").raise_for_status()

    first = ask(agent, f"Hi, this is Walter Brooks, booking {PNR}. WPD 1042 got cancelled. "
                       "What are my options to get to PHX today? Don't change anything yet.")
    print("Agent:", answer(first), "\n   rebookings so far:", rebookings())

    second = ask(agent, "Yes, please book me on that first option.", history=first["messages"])
    print("\nAgent:", answer(second), "\n   rebookings now:", rebookings())
    return second["messages"]


if __name__ == "__main__":
    main()
