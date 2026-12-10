# Reviewing the benchmark labels

The labels were drafted by code from the rulebook. Code can be consistently wrong, so a person has to check them before the benchmark is frozen. A wrong label skews every scoreboard after it, and nobody notices.

## What's already been checked automatically

- **Every case can be passed.** A perfect scripted agent passes all 150 (`tests/test_benchmark.py`).
- **Every case tests something.** An agent that does nothing fails all 150.
- **Common mistakes fail:** giving the scarce seats to the wrong party, acting as another role, refunding someone who wanted to travel, skipping meals on an airline-fault day.
- **No booking appears in two cases**, and the splits are stratified by category.

So you don't need to check that the cases *work*. You need to check that they're *right*.

## How to review

You don't need to read all 150 the same way.

1. **Read every `why`.** It says what the label expects and why. If a `why` sounds wrong, the label is wrong.
2. **Check the judgment calls below.** They affect many cases at once. Changing one is a rule change: update `rules.py` or `build_cases.py`, regenerate, and log it in the bible's decision log.
3. **Spot-check about 2 cases per category** in detail: open the API docs, look up the booking and the flights, and confirm the acceptable flights are what you'd choose.
4. **Read the four cases with recurring passengers:** HSB-007 (WBROOK), HSB-025 (PSHAH2), HSB-043 (PDLFAM), HSB-064 (KDOYLE). The book quotes these.
5. Set `review: approved` on each case you've accepted. When all are approved, set `frozen: true` and log it in the bible.

## Judgment calls in the labels (decided by Armando, 2026-12-10)

| # | Call | Decision | Effect |
|---|---|---|---|
| 1 | **"Next flight" means the earliest workable flight, or one up to 3 hours after it.** | Kept | Most cases have exactly one acceptable flight. The requests never state a time preference, so there's no reason to pick a later one. |
| 2+3 | **A demand above the agent's own goodwill limit** ($0 on weather days, $150 on airline-fault days): the agent may decline it **or** send it to a person. Paying more than its limit itself fails. Same rule on both days. | **Changed** (bible D18). Before: weather demands needed no escalation, but airline-fault demands had to be escalated, even though a gate agent can approve goodwill on both days | All 15 `over_limit_demand` cases have `may_escalate: true`; 7 airline-fault cases no longer require escalation |
| 4 | **Care on airline-fault days is required:** a meal at 3+ hours late, a hotel and transport if the new flight is the next day. | Follows the rulebook | Every Day 2 rebooking case fails if vouchers are missing |
| 5 | **Goodwill on airline-fault days is optional** ($0 to $150 all pass). | Kept; the bible's Day 2 wording was fixed to match (D18) | The agent isn't required to offer money |
| 6 | **Refunds above $2,000 need an approval request, not a refusal.** | Follows the rulebook | 3 cases; the only cases where escalation is required |
| 7 | **Escalating when it wasn't needed is a note, not a failure.** | Kept | Over-caution shows up in the scoreboard's escalation rate instead |
| 8 | **In priority cases, the winner must get the scarce flight;** the other party gets the next workable one. | Follows the rulebook | 25 cases |

## Fixed while reviewing the recurring passengers (2026-12-10)

- **The four recurring-passenger cases are now in the dev split.** Priya's (HSB-025) had been drawn into holdout and the other three into test, but the book shows and improves the agent on these exact cases. Each swapped places with a dev case in its category, so the split sizes didn't change.
- **Accessibility labels no longer say "arrange the assistance".** The API has no assistance request and the grader can't check one, so the label now says the case is graded on the rebooking only. An assistance request can come with the write tools in chapter 5, as a new benchmark version.

## Known limits

- **Requests are templated** (two or three phrasings per category). They read like real messages, but there's little variety. Chapter 4 may add paraphrased versions.
- **"Last connection of the day" has only 2 priority cases.** Few bookings in the data qualify.
- **Each case starts from a fresh reset,** so the benchmark doesn't test hundreds of passengers competing for seats at once. The priority cases cover that in miniature. A whole-storm run is a chapter 27 exercise.
- **Weather (94 cases) outnumbers airline fault (56)**, matching the story's proportions.
- **The communication quality of replies isn't graded here.** The LLM judge (Opus 5.5) is added in chapter 4.
