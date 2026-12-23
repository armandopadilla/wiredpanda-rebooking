"""Who is calling? Over stdio a server can't tell; over HTTP, a signed token says.

First, step 1's kind of server, asked "who is calling?": over stdio there's no request and no
token, only the subprocess's environment, so the answer is nobody. Then the WiredPanda server over
Streamable HTTP, called with a token the app signs for Priya Shah: her booking is answered, the
Padilla family's is refused, and a call with no token never reaches a tool.
Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch07_mcp.step3_who_is_calling
"""

import asyncio
import socket
import threading
import time

import uvicorn
from fastmcp import Client, FastMCP
from fastmcp.server.dependencies import get_access_token

from agent import api_client
from mcp_server import identity
from mcp_server.server import build_server


async def over_stdio() -> str:
    mcp = FastMCP("who-am-i")

    @mcp.tool
    def who_is_calling() -> str:
        """Say who the server thinks is calling."""
        token = get_access_token()
        return token.claims["sub"] if token else "nobody: no token, so no caller"

    async with Client(mcp) as client:  # in memory, like stdio: no HTTP request, no token
        return (await client.call_tool("who_is_calling", {})).data


def serve_wiredpanda() -> str:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(build_server().http_app(), port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}/mcp"


async def over_http(url: str, priya: str) -> dict:
    token = identity.issue_token("chat-step3", passenger_id=priya)  # what the app does at sign-in
    out = {}
    async with Client(url, auth=token) as client:
        for pnr in ("PSHAH2", "PDLFAM"):
            answer = (await client.call_tool("get_reservation", {"pnr": pnr})).data
            out[pnr] = answer.get("error", {}).get("code") or "answered"
    try:
        async with Client(url) as client:  # no token
            await client.call_tool("get_reservation", {"pnr": "PSHAH2"})
        out["no token"] = "answered"
    except Exception as e:
        out["no token"] = f"refused ({type(e).__name__})"
    return out


def main() -> dict:
    print("Over stdio, the tool says:", asyncio.run(over_stdio()))
    priya = api_client.get("/reservations/PSHAH2")["passengers"][0]["passenger_id"]
    results = asyncio.run(over_http(serve_wiredpanda(), priya))
    for what, outcome in results.items():
        print(f"Signed in as Priya, {what}: {outcome}")
    return results


if __name__ == "__main__":
    main()
