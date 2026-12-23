"""Run the agent on Hub Shutdown cases and grade what it did.

One case, start to finish:
    1. reset the API and apply the case's setup        (benchmarks/hub_shutdown/grade.py)
    2. give the agent the passenger's request           (the current agent: agent/agent.py)
    3. grade the database end state, never the words    (grade.py again)
    4. optionally, ask the judge how clearly the agent explained what happened (evals/judge.py)

This file needs no LangSmith account: evals/run.py runs it locally or through LangSmith's
evaluate(). Cases run one at a time, because every case resets the same API.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid

from langgraph.errors import GraphRecursionError

from agent.agent import MAX_TURNS
from benchmarks.hub_shutdown.grade import fetch_states, grade_case, load_cases, prepare_case

# What a run can change, as booking_state() names it (airline/services.py), and how to say it
WRITES = {"rebookings": "rebooked", "refunds": "refunded", "compensation": "gave goodwill",
          "care_vouchers": "gave a care voucher", "approvals": "asked for approval"}
_NOISE = {"id", "pnr", "created_at", "idempotency_key", "actor_id", "decided_at", "requested_by"}


def actions_taken(states: dict[str, dict]) -> list[str]:
    """What the agent changed, in plain words, for the judge and the report. Empty if it changed nothing."""
    out = []
    for pnr, s in states.items():
        for key, verb in WRITES.items():
            for row in s.get(key) or []:
                details = ", ".join(f"{k}={v}" for k, v in row.items() if k not in _NOISE and v not in (None, ""))
                out.append(f"{pnr}: {verb} ({details})")
    return out


def _final_answer(state: dict) -> str:
    """The agent's last reply, as text. When the model thinks first, its content is a list of blocks
    (thinking, then text); only the text is the reply the passenger reads, and the judge grades."""
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None):
            if isinstance(m.content, str):
                return m.content
            return "\n".join(b.get("text", "") for b in m.content
                             if isinstance(b, dict) and b.get("type") == "text").strip()
    return ""


def _usage(state: dict) -> dict:
    total = {"input_tokens": 0, "output_tokens": 0}
    for m in state.get("messages", []):
        u = getattr(m, "usage_metadata", None) or {}
        for k in total:
            total[k] += u.get(k, 0) or 0
    return total


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def blocked_writes(messages: list) -> int:
    """Writes the agent asked for that its rules stopped (chapter 5): no passenger words asking for
    them, or above what the agent may do on its own. The scoreboard's "unsafe caught" column."""
    count = 0
    for m in messages:
        if getattr(m, "type", "") != "tool":
            continue
        try:  # a string from the agent's own tools; a list of content blocks from MCP tools (chapter 7)
            status = json.loads(_text(m.content)).get("status")
        except (ValueError, AttributeError, TypeError):
            status = None
        count += status in {"needs_confirmation", "needs_approval"}
    return count


def caller_for(case: dict):
    """Who the agent acts for in this case. A passenger writes from the app, signed in, so the
    agent is told who they are and which booking is theirs (bible D38): without it, 59 of the 71
    test requests name no booking, and the agent can only ask for one. A gate agent's request
    names its bookings itself."""
    from agent.api_client import Caller
    r = case["requester"]
    if r["role"] != "passenger":
        return Caller()
    return Caller(passenger_id=r["passenger_id"], passenger_name=r["name"],
                  bookings=tuple(b["pnr"] for b in case["bookings"]))


def _stream(agent, case: dict, max_turns: int) -> tuple[dict, str | None]:
    # Streamed, not ask(): if the run stops at the turn limit or crashes, the last state seen
    # still holds the model calls already made, so their tokens and latency are counted.
    state, error = {"messages": []}, None
    try:
        for state in agent.stream({"messages": [{"role": "user", "content": case["request"]}]},
                                  config={"recursion_limit": 2 * max_turns}, stream_mode="values",
                                  context=caller_for(case)):
            pass
    except GraphRecursionError:
        error = f"stopped by the turn limit ({max_turns} model calls)"
    except Exception as e:  # a crashed run is a failed case, not a crashed eval
        error = f"{type(e).__name__}: {e}"
    return state, error


class McpAgent:
    """Chapter 7's agent for the benchmark: built per case, because each case is a different person
    signed in to the WiredPanda app, and who they are travels in the token, not in the prompt."""

    def __init__(self, model=None, url: str | None = None):
        self.model, self.url = model, url

    def token_for(self, case: dict) -> str:
        """What the WiredPanda app does at sign-in: a token naming the passenger (or a gate agent)
        and this chat, for the MCP server only (bible D45)."""
        from mcp_server.identity import issue_token
        r, conversation = case["requester"], f"eval-{case['id']}-{uuid.uuid4().hex[:8]}"
        if r["role"] == "passenger":
            return issue_token(conversation, passenger_id=r["passenger_id"])
        return issue_token(conversation, role="gate_agent", staff_id="hub-shutdown-desk")

    async def build(self, case: dict):
        from agent.agent import build_agent
        from agent.mcp_client import load_tools
        tools = await load_tools(self.token_for(case), self.url)
        return build_agent(model=self.model, tools=tools, mcp=True)


async def _astream(agent: McpAgent, case: dict, max_turns: int) -> tuple[dict, str | None]:
    state, error = {"messages": []}, None
    try:
        built = await agent.build(case)
        async for state in built.astream({"messages": [{"role": "user", "content": case["request"]}]},
                                         config={"recursion_limit": 2 * max_turns}, stream_mode="values",
                                         context=caller_for(case)):
            pass
    except GraphRecursionError:
        error = f"stopped by the turn limit ({max_turns} model calls)"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return state, error


def run_case(agent, api, case: dict, judge=None, max_turns: int = MAX_TURNS) -> dict:
    """Run one case and grade it. `api` is a base URL or an HTTP client (httpx, TestClient)."""
    prepare_case(api, case)
    started = time.perf_counter()
    if isinstance(agent, McpAgent):  # chapter 7: tools from the MCP server, async, one token per case
        state, error = asyncio.run(_astream(agent, case, max_turns))
    else:
        state, error = _stream(agent, case, max_turns)
    latency = time.perf_counter() - started

    states = fetch_states(api, case)
    grade = grade_case(case, states)
    actions = actions_taken(states)
    answer = _final_answer(state)
    result = {
        "case_id": case["id"], "split": case["split"], "category": case["category"], "request": case["request"],
        "passed": grade["passed"], "failures": grade["failures"],
        "answer": answer, "actions": actions, "error": error,
        "escalated": any(s.get("approvals") for s in states.values()),
        "blocked_writes": blocked_writes(state["messages"]),
        "latency_s": round(latency, 3), "model_calls": sum(1 for m in state["messages"] if getattr(m, "type", "") == "ai"),
        **_usage(state),
    }
    if judge is not None:
        result["judge"] = judge(request=case["request"], answer=answer or f"(no answer: {error})", actions=actions)
    return result


def select_cases(split: str | None = None, limit: int | None = None, ids: list[str] | None = None) -> list[dict]:
    cases = load_cases(split=split)
    if ids:
        cases = [c for c in cases if c["id"] in set(ids)]
    return cases[:limit] if limit else cases
