# Chapter 3: the ReAct loop

Five small steps, from one model call to an agent that returns data and knows when to stop.

| Step | File | What it shows |
|---|---|---|
| 1 | `step1_one_call.py` | One call to Claude on Bedrock. It can't look anything up. |
| 2 | `step2_loop_by_hand.py` | The loop written by hand: reason, act, observe, stop. |
| 3 | `step3_langchain_agent.py` | The same loop with LangChain's `create_agent`. |
| 4 | `step4_controls.py` | Other ways a run ends: a `return_direct` tool, a tool-call limit and a model-call limit. |
| 5 | `step5_structured_response.py` | The agent's answer as a Pydantic object. |

## Before you run them

1. AWS credentials that can call Bedrock, and access to Claude Sonnet 5.5 in your account.
2. Copy `.env.example` to `.env`, set `AWS_REGION` (and `AWS_PROFILE` only if you use a named profile), and load it (`set -a; source .env; set +a`). Credentials stay in your AWS setup, not in `.env`.
3. Steps 2 to 5 need the API running in another terminal: `uvicorn api.main:app`.

Run each step from the repo root, for example:

```bash
python -m examples.ch03_react_loop.step1_one_call
```

`pytest` runs all five steps offline with a scripted model, so the tests need no AWS account.
