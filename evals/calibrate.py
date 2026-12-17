"""Check the judge against your own labels before trusting it.

1. Export a sample of judged replies from a run:
       python -m evals.calibrate export evals/results/<run> --n 20
   This writes labels.csv in that folder, blind: no judge verdicts, rows shuffled. The judge's
   verdicts go to judge_key.json, which only `score` reads. Fill the your_label column with pass or
   fail, judging each reply by the same four rules the judge uses (evals/judge.py).
   (First version showed the judge's verdict next to the label column, fails first. The labels came
   back matching it row for row, including near-identical replies labelled opposite ways: kappa 1.00
   that measured copying, not agreement.)
2. Score the agreement:
       python -m evals.calibrate score evals/results/<run>/labels.csv

Before trusting either number, check the judge agrees with itself:
       python -m evals.calibrate repeat evals/results/<run> --n 20 --times 3
   This grades the same sample of replies (the ones export picks) several times each. A reply
   that passes once and fails once tells you the judge's rules leave room to flip, whatever the
   agent did. About n x times judge calls.

After changing the judge's prompt, grade a finished run's replies again without re-running the agent:
       python -m evals.calibrate rejudge evals/results/<run>
   This writes runs.rejudged.jsonl beside runs.jsonl (which stays as it was). One judge call per run.
   Then check the changed judge on fresh cases:
       python -m evals.calibrate export evals/results/<run> --n 20 --seed 1 --runs runs.rejudged.jsonl

Raw agreement misleads when most replies pass: a judge that always says "pass" agrees often and
catches nothing. Cohen's kappa corrects for agreement by chance (1 is perfect, 0 is chance level).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

FIELDS = ["row", "case_id", "request", "answer", "actions", "your_label"]


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement between two raters on pass/fail, corrected for chance."""
    n = len(a)
    if n == 0:
        return 0.0
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def sample_judged(run_dir: Path, n: int, seed: int = 0, runs_file: str = "runs.jsonl",
                  exclude_cases: set[str] = frozenset()) -> list[dict]:
    """Half judge-failed, half judge-passed replies, so the sample can show disagreement either way.
    The same seed gives the same sample, so export and repeat look at the same replies."""
    runs = [json.loads(line) for line in (run_dir / runs_file).read_text().splitlines() if line.strip()]
    judged = [r for r in runs if r.get("judge") and r["case_id"] not in exclude_cases]
    if not judged:
        raise SystemExit(f"No judged replies left in {runs_file}: run it with --judge first.")
    passed = [r for r in judged if r["judge"]["score"]]
    failed = [r for r in judged if not r["judge"]["score"]]
    rng = random.Random(seed)
    sample = rng.sample(failed, min(n // 2, len(failed)))
    sample += rng.sample(passed, min(n - len(sample), len(passed)))
    return sample


def _names(seed: int) -> tuple[str, str]:
    suffix = "" if seed == 0 else f"_seed{seed}"
    return f"labels{suffix}.csv", f"judge_key{suffix}.json"


def labelled_cases(run_dir: Path) -> set[str]:
    """Cases already sent out for labelling, in any earlier export."""
    return {v["case_id"] for f in run_dir.glob("judge_key*.json") for v in json.loads(f.read_text()).values()}


def export(run_dir: Path, n: int, seed: int = 0, runs_file: str = "runs.jsonl") -> Path:
    """seed 0 writes labels.csv; any other seed writes labels_seed<N>.csv from cases not labelled
    before, so a changed judge is checked on replies it wasn't tuned on."""
    labels_name, key_name = _names(seed)
    out = run_dir / labels_name
    if out.exists() and any(r["your_label"].strip() for r in csv.DictReader(out.open())):
        raise SystemExit(f"{out} already has your labels: use another --seed.")
    exclude = labelled_cases(run_dir) if seed != 0 else set()
    sample = sample_judged(run_dir, n, seed, runs_file, exclude)
    random.Random(seed + 1).shuffle(sample)  # the sample is fails-then-passes; order mustn't give it away
    key = {}
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, r in enumerate(sample, 1):
            w.writerow({"row": i, "case_id": r["case_id"], "request": r.get("request", ""), "answer": r["answer"],
                        "actions": "\n".join(r["actions"]) or "(none)", "your_label": ""})
            key[str(i)] = {"case_id": r["case_id"], "repetition": r.get("repetition", 1), "graded_from": runs_file,
                           "judge_score": "pass" if r["judge"]["score"] else "fail",
                           "judge_comment": r["judge"].get("comment", "")}
    (run_dir / key_name).write_text(json.dumps(key, indent=2))
    return out


def score(labels: Path) -> dict:
    key_name = labels.name.replace("labels", "judge_key", 1).replace(".csv", ".json")
    key = json.loads((labels.parent / key_name).read_text())
    rows = [r for r in csv.DictReader(labels.open()) if r["your_label"].strip().lower() in {"pass", "fail"}]
    judge = [key[r["row"]]["judge_score"] == "pass" for r in rows]
    you = [r["your_label"].strip().lower() == "pass" for r in rows]
    agree = sum(j == y for j, y in zip(judge, you))
    return {"labelled": len(rows), "agreement": agree / len(rows) if rows else 0.0,
            "kappa": cohens_kappa(judge, you),
            "judge_pass_you_fail": sum(j and not y for j, y in zip(judge, you)),
            "judge_fail_you_pass": sum(y and not j for j, y in zip(judge, you)),
            "disagreements": [{"row": r["row"], "case_id": r["case_id"], "you": "pass" if y else "fail",
                               "judge": "pass" if j else "fail", "judge_comment": key[r["row"]]["judge_comment"]}
                              for r, j, y in zip(rows, judge, you) if j != y]}


def repeat(run_dir: Path, n: int, times: int, judge=None, seed: int = 0) -> dict:
    """Grade the same replies `times` times each. flip_rate: share of replies whose verdicts differ."""
    if judge is None:
        from evals.judge import make_judge
        judge = make_judge()
    rows = []
    for r in sample_judged(run_dir, n, seed):
        verdicts = [bool(judge(request=r.get("request", ""), answer=r["answer"] or "", actions=r["actions"])["score"])
                    for _ in range(times)]
        rows.append({"case_id": r["case_id"], "repetition": r.get("repetition", 1), "category": r.get("category"),
                     "original": bool(r["judge"]["score"]), "verdicts": verdicts, "answer": r["answer"]})
    (run_dir / "repeat.json").write_text(json.dumps(rows, indent=2))
    flips = [row for row in rows if len(set(row["verdicts"])) > 1]
    all_verdicts = [v for row in rows for v in row["verdicts"]]
    return {"replies": len(rows), "times": times, "flipped": len(flips),
            "flip_rate": len(flips) / len(rows) if rows else 0.0,
            "pass_rate": sum(all_verdicts) / len(all_verdicts) if all_verdicts else 0.0,
            "matches_original": (sum(v == row["original"] for row in rows for v in row["verdicts"]) / len(all_verdicts)
                                 if all_verdicts else 0.0)}


def rejudge(run_dir: Path, judge=None) -> dict:
    """Grade every reply in a run again with the current judge. The agent isn't run; pass/fail is untouched."""
    if judge is None:
        from evals.judge import make_judge
        judge = make_judge()
    runs = [json.loads(line) for line in (run_dir / "runs.jsonl").read_text().splitlines() if line.strip()]
    changed = 0
    out = []
    for r in runs:
        old = r.get("judge")
        new = judge(request=r.get("request", ""), answer=r["answer"] or "", actions=r["actions"])
        changed += old is not None and bool(old["score"]) != bool(new["score"])
        out.append({**r, "judge": new, "previous_judge": old})
    (run_dir / "runs.rejudged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    scores = [bool(r["judge"]["score"]) for r in out]
    before = [bool(r["previous_judge"]["score"]) for r in out if r["previous_judge"]]
    return {"runs": len(out), "changed": changed,
            "pass_rate": sum(scores) / len(scores) if scores else 0.0,
            "previous_pass_rate": sum(before) / len(before) if before else None}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Calibrate the judge against your own labels.")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("run_dir", type=Path)
    e.add_argument("--n", type=int, default=20)
    e.add_argument("--seed", type=int, default=0, help="a new seed gives a new sample from cases not labelled "
                   "before: check a changed judge on replies it wasn't tuned on")
    e.add_argument("--runs", default="runs.jsonl", help="runs.rejudged.jsonl to sample the re-graded verdicts")
    s = sub.add_parser("score")
    s.add_argument("labels", type=Path)
    rp = sub.add_parser("repeat")
    rp.add_argument("run_dir", type=Path)
    rp.add_argument("--n", type=int, default=20)
    rp.add_argument("--times", type=int, default=3)
    rp.add_argument("--seed", type=int, default=0)
    rj = sub.add_parser("rejudge")
    rj.add_argument("run_dir", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "rejudge":
        r = rejudge(args.run_dir)
        prev = f"{r['previous_pass_rate']:.1%}" if r["previous_pass_rate"] is not None else "n/a"
        print(f"{r['runs']} replies graded again: judge pass rate {r['pass_rate']:.1%} (was {prev}); "
              f"{r['changed']} verdicts changed. Saved in {args.run_dir / 'runs.rejudged.jsonl'}.")
    elif args.cmd == "repeat":
        r = repeat(args.run_dir, args.n, args.times, seed=args.seed)
        print(f"{r['replies']} replies x {r['times']} gradings: {r['flipped']} flipped ({r['flip_rate']:.0%}). "
              f"Pass rate {r['pass_rate']:.0%}; {r['matches_original']:.0%} of gradings match the original run. "
              f"Details in {args.run_dir / 'repeat.json'}.")
    elif args.cmd == "export":
        out = export(args.run_dir, args.n, args.seed, args.runs)
        print(f"Wrote {out} (blind: the judge's verdicts are in {_names(args.seed)[1]}; "
              "don't open it until you've scored). Fill in your_label (pass or fail), then run score.")
    else:
        r = score(args.labels)
        print(f"{r['labelled']} labelled: agreement {r['agreement']:.0%}, Cohen's kappa {r['kappa']:.2f}. "
              f"Judge passed what you failed: {r['judge_pass_you_fail']}; judge failed what you passed: "
              f"{r['judge_fail_you_pass']}.")
        for d in r["disagreements"]:
            print(f"  row {d['row']} {d['case_id']}: you {d['you']}, judge {d['judge']}. Judge said: {d['judge_comment'][:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
