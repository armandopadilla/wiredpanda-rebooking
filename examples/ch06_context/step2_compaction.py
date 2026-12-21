"""Compaction, without a model bill: scripted models stand in for Claude.

1. SummarizationMiddleware with no trigger never summarizes: its trigger defaults to None.
2. With a trigger, the oldest messages become one summary and the newest are kept.
3. Summarizing only between turns keeps the request being worked on: it's the newest message
   when a turn starts.
Needs nothing running.
Run: python -m examples.ch06_context.step2_compaction
"""

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from agent.context import summarize_old_messages


class Scripted(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):  # the fake ignores tool definitions
        return self


def queue(passengers: int) -> list:
    """A conversation that has already handled `passengers` people."""
    out = []
    for i in range(passengers):
        out += [HumanMessage(f"Next at the desk, booking ABC{i:03d}: my flight was cancelled."),
                AIMessage(f"ABC{i:03d} rebooked onto the next flight. " + "detail " * 40)]
    return out + [HumanMessage("Next at the desk, booking WBROOK.")]


def run(middleware) -> list:
    model = Scripted(responses=[AIMessage("Looking up WBROOK.")])
    agent = create_agent(model, tools=[], middleware=[middleware])
    return agent.invoke({"messages": queue(30)})["messages"]


def main() -> tuple[int, int]:
    summary = Scripted(responses=[AIMessage("## HANDLED\nABC000 to ABC029: rebooked.\n## OPEN\nNone\n"
                                            "## RULES THAT CAME UP\nNone")])
    untouched = run(SummarizationMiddleware(summary))  # no trigger given
    print(f"1. No trigger: {len(untouched)} messages, nothing summarized")

    compacted = run(summarize_old_messages(summary, trigger_tokens=2_000, keep_messages=4))
    print(f"2. Trigger at 2,000 tokens, keep 4: {len(compacted)} messages. The first one now reads:")
    print("   " + compacted[0].content.replace("\n", "\n   ")[:200])
    kept = [m.content for m in compacted if m.type == "human"][-1]
    print(f"3. The newest request is still there: {kept!r}")
    return len(untouched), len(compacted)


if __name__ == "__main__":
    main()
