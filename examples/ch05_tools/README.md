# Chapter 5 examples

| Step | What it shows | Needs |
|---|---|---|
| `step1_what_the_model_sees.py` | a tool's definition as the model reads it; `runtime` is hidden | nothing |
| `step2_retries.py` | a brief outage is retried, a refusal is not (uses `/admin/faults`) | the API running |
| `step3_idempotency.py` | the same rebooking sent twice happens once | the API running |
| `step4_confirm_in_chat.py` | the agent proposes, the passenger says yes, then it rebooks | the API running, `.env` loaded, Bedrock |

The agent these build up to is `agent/agent.py`; its tools are in `agent/tools.py`, the approval
rules in `agent/approval_rules.py`, and the saved tool contract in `agent/tool_contracts.json`.
