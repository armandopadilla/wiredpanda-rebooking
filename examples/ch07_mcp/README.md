# Chapter 7 examples

| Step | What it shows | Needs |
|---|---|---|
| `step1_hello_server.py` | the smallest MCP server: one tool, over stdio | nothing |
| `step2_call_it.py` | a client starts step 1, lists its tools and calls one | nothing |
| `step3_who_is_calling.py` | over stdio a server can't tell who is calling; over HTTP a signed token says, and the WiredPanda server refuses another passenger's booking and a call with no token | the API running |
| `step4_wiredpanda_over_mcp.py` | the rebooking agent with its tools from the MCP server, signed in as Priya Shah | the API and the MCP server running, `.env` loaded, Bedrock |

The server is `mcp_server/` (`python -m mcp_server` serves it on http://127.0.0.1:8100/mcp). Who is
calling comes from a token the WiredPanda app signs at sign-in (`mcp_server/identity.py`); here the
app is played by `issue_token()`, with a key kept in `var/`. The agent's side is `agent/mcp_client.py`.
To run the benchmark through the server: `python -m evals.run --mcp --split dev --limit 3`.
