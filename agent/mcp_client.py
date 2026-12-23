"""The agent's side of chapter 7: get the tools from the WiredPanda MCP server instead of agent/tools.py.

Three things change for the agent (bible D43, D45):
- Who is calling travels on the connection: the WiredPanda app's token for this chat goes in the
  HTTP Authorization header. No tool argument names the passenger, so the model can't change it.
- The consent check is split. The server refuses a write with no quoted words, but only the agent
  has the conversation, so the agent checks that the quote is really in the passenger's latest
  message before the call leaves for the server (ConsentCheck below).
- MCP tools are async: run the agent with ainvoke or astream (aask in agent/agent.py).
"""

from __future__ import annotations

import json
import os

from fastmcp import Client
from langchain.agents.middleware import AgentMiddleware
from langchain.mcp import MCPAdapter
from langchain_core.messages import ToolMessage

from agent.approval_rules import RULES, Needs, consent_problem
from agent.tools import WriteResult

DEFAULT_URL = "http://127.0.0.1:8100/mcp"
TIMEOUT_S = 60  # per request; MCPAdapter's own default is 300 s, far longer than any tool here needs


def server_url() -> str:
    return os.environ.get("WIREDPANDA_MCP_URL", DEFAULT_URL)


async def load_tools(token: str, url: str | None = None) -> list:
    """Discover the server's tools (tools/list) and wrap them as LangChain tools for create_agent.
    The token rides on every request the tools make, including after this function returns."""
    client = Client(url or server_url(), auth=token, timeout=TIMEOUT_S)
    return await MCPAdapter(client).list_tools()


def _needs_confirmation(request) -> ToolMessage | None:
    call = request.tool_call
    if RULES.get(call["name"]) is not Needs.PASSENGER_WORDS:
        return None
    problem = consent_problem(call["args"].get("passenger_request") or "", (request.state or {}).get("messages") or [])
    if not problem:
        return None
    result = WriteResult(status="needs_confirmation",
                         message=f"Not done: {problem}. Describe this action to the passenger and ask them "
                                 "to confirm; call again with their reply as passenger_request.")
    return ToolMessage(content=json.dumps(result.model_dump()), tool_call_id=call["id"], name=call["name"])


class ConsentCheck(AgentMiddleware):
    """Before a write that needs the passenger's words goes to the server, check the quote is in
    their latest message. The server can't: it never sees the conversation."""

    def wrap_tool_call(self, request, handler):
        return _needs_confirmation(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return _needs_confirmation(request) or await handler(request)
