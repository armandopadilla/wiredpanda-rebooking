"""Run the WiredPanda MCP server over Streamable HTTP. The API must be running too (README).

    python -m mcp_server            # http://127.0.0.1:8100/mcp
"""

import os

from mcp_server.server import build_server


def main() -> None:
    host = os.environ.get("WIREDPANDA_MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("WIREDPANDA_MCP_PORT", "8100"))
    build_server().run(transport="http", host=host, port=port)


if __name__ == "__main__":
    main()
