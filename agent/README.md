# agent/

The rebooking agent. It was empty at tag `ch02-application` and grows one chapter at a time.

| File | What it is | Since |
|---|---|---|
| `config.py` | Settings from environment variables: model ID, AWS Region, API URL | ch 3 |
| `model.py` | Claude Sonnet 5.5 on Bedrock (`ChatBedrockConverse`) | ch 3 |
| `tools.py` | Three read tools and five write tools; every write answers in one shape (`WriteResult`); flight searches come back slimmed | ch 3, ch 5, ch 6 |
| `prompts.py` | The system prompt, with the rulebook (`policies/rulebook.yaml`) written into it | ch 3, ch 5 |
| `agent.py` | `build_agent()` and `ask()`: the ReAct loop with a turn limit; retries and multi-turn from ch 5; `compaction=True` from ch 6 | ch 3, ch 5, ch 6 |
| `api_client.py` | Calls the WiredPanda API: who the agent acts as, idempotency keys, which errors to retry; a conversation ID that survives compaction | ch 5, ch 6 |
| `approval_rules.py` | What each write needs before it runs: the passenger's own words, or nothing | ch 5 |
| `tool_contracts.py`, `tool_contracts.json` | The tool definitions the model is promised, saved and checked by a test | ch 5 |
| `context.py` | Context engineering: slim tool results, clear old ones, summarize old turns between turns (`compaction_middleware`) | ch 6 |
