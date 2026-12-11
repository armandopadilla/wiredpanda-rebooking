"""The WiredPanda rebooking agent, chapter 3: a ReAct loop with one read tool."""

from langchain.agents import create_agent

from agent.prompts import SYSTEM_PROMPT
from agent.tools import get_reservation

MAX_TURNS = 5  # model calls per question, at most


def build_agent(model=None, response_format=None):
    """The loop: call the model; if it asks for tools, run them and call it again."""
    if model is None:
        from agent.model import make_model
        model = make_model()
    return create_agent(model, tools=[get_reservation], system_prompt=SYSTEM_PROMPT,
                        response_format=response_format)


def ask(agent, question: str, max_turns: int = MAX_TURNS) -> dict:
    """Run one question through the loop and return the final state.

    LangGraph counts graph steps, not turns: here each turn is two steps (the model, then
    the tools). So 2 * max_turns allows max_turns model calls; if the last one still asks
    for a tool, the run raises GraphRecursionError instead of answering. Middleware adds
    steps of its own, so with middleware use ModelCallLimitMiddleware instead (step 4).
    """
    return agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 2 * max_turns},
    )
