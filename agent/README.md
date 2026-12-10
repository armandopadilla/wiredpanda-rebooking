# agent/

The rebooking agent. It was empty at tag `ch02-application` and grows one chapter at a time.

| File | What it is | Since |
|---|---|---|
| `config.py` | Settings from environment variables: model ID, AWS Region, API URL | ch 3 |
| `model.py` | Claude Sonnet 5.5 on Bedrock (`ChatBedrockConverse`) | ch 3 |
| `tools.py` | `get_reservation`, the agent's one read tool | ch 3 |
| `prompts.py` | The system prompt | ch 3 |
| `agent.py` | `build_agent()` and `ask()`: the ReAct loop with a turn limit | ch 3 |
