"""The rebooking agent with its tools from the WiredPanda MCP server.

Priya Shah signs in to the WiredPanda app, which gives her chat a token. The agent gets its eight
tools from the server with that token on the connection, so the server knows who it acts for, and
the model never sees or sets it. The tools are async, so the agent runs with aask.
Start the API (uvicorn api.main:app) and the MCP server (python -m mcp_server), load .env, then:
Run: python -m examples.ch07_mcp.step4_wiredpanda_over_mcp
"""

import asyncio

from agent import api_client
from agent.agent import aask, build_agent
from agent.api_client import Caller
from agent.mcp_client import load_tools
from mcp_server.identity import issue_token

REQUEST = "My flight to New York was cancelled. Please get me on the next flight."


async def main(model=None, url: str | None = None) -> dict:
    booking = api_client.get("/reservations/PSHAH2")
    priya = booking["passengers"][0]
    token = issue_token("chat-step4", passenger_id=priya["passenger_id"])  # the app, at sign-in
    tools = await load_tools(token, url)
    print("Tools from the server:", ", ".join(t.name for t in tools))
    agent = build_agent(model=model, tools=tools, mcp=True)
    # The app still tells the agent who is signed in, for the prompt; the server checks the token.
    caller = Caller(passenger_id=priya["passenger_id"], bookings=("PSHAH2",),
                    passenger_name=f"{priya['first_name']} {priya['last_name']}")
    state = await aask(agent, REQUEST, caller=caller)
    reply = state["messages"][-1]
    print("\nAgent:", reply.content if isinstance(reply.content, str) else reply.text)
    return state


if __name__ == "__main__":
    asyncio.run(main())
