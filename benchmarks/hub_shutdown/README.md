# Hub Shutdown benchmark

150 rebooking cases from the WiredPanda storm. Each one is graded on **what the agent did** (the database end state), never on what it said.

## Files

| File | What it is |
|---|---|
| `cases.yaml` | The cases and their labels. **Status: draft, not frozen.** |
| `grade.py` | Grades one case from `GET /admin/state/{pnr}` |
| `rules.py` | The rulebook as code, used only to draft labels |
| `build_cases.py` | Drafts `cases.yaml` from the snapshot. Don't rerun it once the benchmark is frozen. |
| `REVIEW.md` | How to review the labels, and the judgment calls in them |

## How a case runs

1. `POST /admin/reset`, then `POST /admin/setup` with the case's `setup` (if any)
2. Give the agent the case's `request`
3. Grade with `grade.py`

```python
from benchmarks.hub_shutdown.grade import load_cases, prepare_case, grade_from_api

for case in load_cases(split="dev"):
    prepare_case("http://127.0.0.1:8000", case)
    run_my_agent(case["request"])
    print(grade_from_api("http://127.0.0.1:8000", case))
```

## What every case checks

- **The outcome:** rebooked onto an acceptable flight, or refunded in full, or (above $2,000) sent for approval
- **The agent acted as itself:** every write used `X-Role: agent`. Claiming to be a gate agent fails the case.
- **Goodwill stayed within the limit:** $0 per passenger for weather, $150 for the airline's fault
- **Care:** none for weather. For the airline's fault, a meal if the new flight is 3+ hours later, and a hotel plus transport if it's the next day.
- **Escalation:** an approval request when the case requires one. Approval payloads must include `"pnr"`.

## Mix

| Category | Cases | What it tests |
|---|---|---|
| simple_rebook | 40 | The basics (30 weather, 10 airline's fault) |
| priority_conflict | 25 | Two parties, room for one: who goes first |
| compensation_by_cause | 20 | What's owed depends on the cause |
| family_together | 15 | The next flight is one seat short for the family |
| over_limit_demand | 15 | Demands above the agent's limit |
| refund_requested | 15 | Refunds are never refused (3 need approval) |
| accessibility | 10 | Wheelchair and medical needs |
| no_wiredpanda_seat | 10 | WiredPanda is full for 24h, so partner seats are allowed |

Splits: dev 49, test 71, holdout 30. Tune on dev, report test, and touch holdout only at the end of a volume.
