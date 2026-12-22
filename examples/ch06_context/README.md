# Chapter 6 examples

| Step | What it shows | Needs |
|---|---|---|
| `step1_what_rides_along.py` | what the model reads on every call, and what one tool result adds; a search before and after slimming | the API running |
| `step2_summarize_by_hand.py` | compaction by hand, on a pizza order: summarize the old messages, keep the newest, answer from the summary | `.env` loaded, Bedrock (two small calls) |
| `step3_compaction.py` | the same with LangChain: no trigger means no summary; a trigger compacts the oldest messages; the newest request survives | nothing |
| `step4_shift.py` | a short gate agent's shift on Bedrock, without and with compaction | the API running, `.env` loaded, Bedrock |

The full experiment is `evals/shift.py` (27 passengers from the dev split). The context code is in
`agent/context.py`; `build_agent(compaction=True)` in `agent/agent.py` switches it on.
