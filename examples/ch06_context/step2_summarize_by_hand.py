"""Compaction by hand: summarize the old messages, keep the newest, and carry on.

Nothing here is WiredPanda, and nothing is automatic. A chat model only knows the messages you send
it on each call. So to shrink a conversation, you replace its older messages with one summary
message, written by a model, and keep the newest messages as they are. That's all a summarizing
library does for you; step 3 uses LangChain's.
Load .env first (Bedrock): two calls to Claude, one to write the summary, one to answer from it.
Run: python -m examples.ch06_context.step2_summarize_by_hand
"""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

from agent.model import make_model

CONVERSATION = [
    HumanMessage("Hi, I'd like a large pizza delivered to 12 Elm Street."),
    AIMessage("Sure. What toppings would you like?"),
    HumanMessage("Half pepperoni, half mushroom. And a bottle of cola."),
    AIMessage("Got it: a large pizza, half pepperoni and half mushroom, plus a cola, to 12 Elm Street."),
    HumanMessage("Actually, make the mushroom half olives instead."),
    AIMessage("Done: half pepperoni, half olives."),
    HumanMessage("And can you deliver at 7 pm instead of right away?"),
    AIMessage("Yes, delivery is now set for 7 pm."),
    HumanMessage("Great. What's my order again?"),  # the newest message: kept as it is
]

SUMMARY_PROMPT = """Summarize this conversation for whoever takes it over.
Keep what was decided, with exact addresses, items and times. Leave out small talk.

{transcript}"""


def summarize_by_hand(messages: list, keep: int, model) -> list:
    """Replace all but the newest `keep` messages with one summary message."""
    old, newest = messages[:-keep], messages[-keep:]
    transcript = "\n".join(f"{m.type}: {m.content}" for m in old)
    summary = model.invoke(SUMMARY_PROMPT.format(transcript=transcript)).text
    return [HumanMessage(f"Summary of the conversation so far:\n{summary}")] + newest


def show(title: str, messages: list) -> None:
    print(f"\n{title}: {len(messages)} messages, ~{count_tokens_approximately(messages)} tokens")
    for m in messages:
        print(f"  {m.type:>5}: {m.content}".replace("\n", "\n         "))


def main(model=None, keep: int = 1) -> tuple[list, list, str]:
    model = model or make_model()
    show("Before", CONVERSATION)
    after = summarize_by_hand(CONVERSATION, keep, model)
    show("After", after)
    answer = model.invoke(after).text  # the model now sees only the summary and the newest message
    print(f"\nThe model's answer, from the summary alone:\n  {answer}")
    return CONVERSATION, after, answer


if __name__ == "__main__":
    main()
