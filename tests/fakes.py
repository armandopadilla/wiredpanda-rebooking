"""Stand-ins for Claude and Bedrock, so chapter 3's code runs in tests without an AWS account."""

import copy

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage


class ScriptedModel(FakeMessagesListChatModel):
    """Replies with the given messages in order and records what it was sent.

    LangChain's fake models can't bind tools, which create_agent needs, so this one
    accepts the tools and ignores them: the script decides which tools get called.
    """

    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def call(name: str, call_id: str = "call_1", **args) -> AIMessage:
    """A model reply that asks for one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)


class FakeBedrock:
    """Replies to bedrock-runtime converse() with scripted responses, and records the requests."""

    def __init__(self, replies: list[dict]):
        self.replies, self.requests = list(replies), []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))  # the caller keeps appending to its list
        return self.replies.pop(0)


def converse_text(text: str) -> dict:
    return {"stopReason": "end_turn", "output": {"message": {"role": "assistant", "content": [
        {"reasoningContent": {"reasoningText": {"text": "thinking..."}}}, {"text": text}]}}}


def converse_tool(pnr: str, tool_use_id: str = "tu_1") -> dict:
    return {"stopReason": "tool_use", "output": {"message": {"role": "assistant", "content": [
        {"toolUse": {"toolUseId": tool_use_id, "name": "get_reservation", "input": {"pnr": pnr}}}]}}}
