# evals/

Chapter 4: measure the agent on the Hub Shutdown benchmark (`benchmarks/hub_shutdown/`).

| File | What it does |
|---|---|
| `hub_shutdown.py` | Runs one case: reset the API, apply the case's setup, run the agent, grade the database end state |
| `judge.py` | The LLM judge (Claude Opus 5.5): grades only how clearly and honestly the agent explained what it did |
| `scoreboard.py` | Turns graded runs into a scoreboard row: success with a 95% interval, pass^k, cost, latency, violations, escalations |
| `run.py` | The command: runs a split, writes `evals/results/<run>/`, optionally records the experiment in LangSmith |
| `calibrate.py` | Checks the judge against your own labels (agreement and Cohen's kappa) |
| `shift.py` | Chapter 6: one long conversation, a gate agent's shift of 27 dev passengers, run without and with compaction. Not a scoreboard row |

Start the API (`uvicorn api.main:app`) and load `.env` in another terminal first. Then:

```bash
python -m evals.run --split dev --limit 3                                 # smoke test: 3 cases, 1 run, no judge
python -m evals.run --split test --repetitions 3 --judge --langsmith      # the scoreboard row
python -m evals.calibrate export evals/results/<run> --n 20               # then fill in your_label
python -m evals.calibrate score evals/results/<run>/labels.csv
python -m evals.shift --compaction off --price-in 2 --price-out 10        # chapter 6: the shift, then again with --compaction on
```

Cases run one at a time, because each one resets the same API. Pass/fail always comes from the
database, never from the judge. Tune on `dev`, report `test`, and leave `holdout` for the end of
the volume (`--holdout` is required to touch it). `--price-in` and `--price-out` take Bedrock's
prices per million tokens; without them the row leaves cost empty.
