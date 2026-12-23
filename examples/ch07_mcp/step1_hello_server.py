"""The smallest MCP server: one tool, served over stdio.

Nothing WiredPanda yet: a departures board with three flights. The client starts this file as a
subprocess and talks to it through stdin and stdout (step 2 does that). Run it on its own and it
just waits for a client to speak MCP on stdin; stop it with Ctrl+C.
Run: python -m examples.ch07_mcp.step1_hello_server
"""

from fastmcp import FastMCP

BOARD = {"WPD101": "on time, gate B12", "WPD202": "delayed 40 minutes, gate B3", "WPD303": "cancelled"}

mcp = FastMCP("departures-board")


@mcp.tool
def get_flight_status(flight: str) -> str:
    """Look up one departure on the board by flight number, e.g. WPD101."""
    return BOARD.get(flight.upper().replace(" ", ""), f"{flight} isn't on the board")


if __name__ == "__main__":
    mcp.run()  # stdio: the default transport
