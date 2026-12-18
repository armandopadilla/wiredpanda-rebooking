"""The WiredPanda rebooking agent.

Chapter 3: a ReAct loop with one read tool. Chapter 5: eight tools that can change bookings, a
retry for errors that may pass (ToolRetryMiddleware), and a caller identity the tools send to the
API (api_client.Caller). A conversation can now span several messages: the caller keeps the
message list and passes it back, so a passenger can confirm in their next message (bible D35).
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ToolRetryMiddleware, dynamic_prompt

from agent.api_client import Caller, TransientAPIError
from agent.prompts import SYSTEM_PROMPT, signed_in_note
from agent.tools import TOOLS

MAX_TURNS = 10  # model calls per message, at most. Chapter 3 allowed 5; a rebooking that also issues care vouchers takes more calls.


def retry_middleware(initial_delay: float = 1.0) -> ToolRetryMiddleware:
    """Retry only what may pass: TransientAPIError (429, 503, the API unreachable). Two retries,
    waiting about 1 s then 2 s, jittered. When they run out, the model gets an error message."""
    return ToolRetryMiddleware(max_retries=2, retry_on=(TransientAPIError,), on_failure="continue",
                               initial_delay=initial_delay, backoff_factor=2.0, max_delay=10.0, jitter=True)


@dynamic_prompt
def signed_in_prompt(request: ModelRequest) -> str:
    """The system prompt, plus who is signed in when the caller says so (bible D38)."""
    return SYSTEM_PROMPT + signed_in_note(request.runtime.context)


def build_agent(model=None, response_format=None, tools=None, retry_delay: float = 1.0):
    """The loop: call the model; if it asks for tools, run them and call it again."""
    if model is None:
        from agent.model import make_model
        model = make_model()
    return create_agent(model, tools=TOOLS if tools is None else tools, system_prompt=SYSTEM_PROMPT,
                        response_format=response_format, middleware=[retry_middleware(retry_delay), signed_in_prompt],
                        context_schema=Caller)


def ask(agent, question: str, max_turns: int = MAX_TURNS, history: list | None = None,
        caller: Caller | None = None) -> dict:
    """Run one message through the loop and return the final state.

    `history` is the conversation so far (the previous call's state["messages"]); pass it back to
    continue the same conversation. LangGraph counts graph steps, not turns: each turn is two steps
    (the model, then the tools), so 2 * max_turns allows max_turns model calls. ToolRetryMiddleware
    wraps tool calls without adding steps.
    """
    messages = [*(history or []), {"role": "user", "content": question}]
    return agent.invoke({"messages": messages}, config={"recursion_limit": 2 * max_turns},
                        context=caller or Caller())
