"""Call step 1's server as an MCP client: start it, ask what tools it has, call one.

Client(Path(...)) starts the server as a subprocess over stdio. tools/list returns each tool's
name, description and input schema; that's all a client (or a model) knows about it.
Run: python -m examples.ch07_mcp.step2_call_it
"""

import asyncio
from pathlib import Path

from fastmcp import Client

SERVER = Path(__file__).with_name("step1_hello_server.py")


async def main() -> dict:
    async with Client(SERVER) as client:
        tools = await client.list_tools()
        for t in tools:
            print(f"{t.name}: {t.description}\n  input: {t.input_schema}")
        result = await client.call_tool("get_flight_status", {"flight": "WPD 202"})
        print(f"\nget_flight_status('WPD 202') -> {result.data}")
        return {"tools": [t.name for t in tools], "answer": result.data}


if __name__ == "__main__":
    asyncio.run(main())
