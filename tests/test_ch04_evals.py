"""Chapter 4's eval harness, with no Bedrock and no LangSmith account.

The model is scripted (tests/fakes.py), the API runs in-process, LangSmith is a fake client, and
the judge is the real ChatBedrockConverse with only the network call replaced.
"""

import json

import pytest
from langchain_core.messages import AIMessage

from agent import api_client, tools
from agent.agent import build_agent
from benchmarks.hub_shutdown.grade import load_cases
from evals import run as run_mod
from evals.calibrate import cohens_kappa, export, rejudge, repeat, sample_judged, score
from evals.hub_shutdown import actions_taken, run_case, select_cases
from evals.judge import COMMUNICATION_PROMPT, make_judge
from evals.scoreboard import scoreboard_row, summarize
from tests.fakes import FakeBedrock, ScriptedModel, answer, call
from tests.test_benchmark import oracle

CASE = next(c for c in load_cases(split="dev") if c["category"] == "simple_rebook")


@pytest.fixture
def api(client, monkeypatch):
    monkeypatch.setattr(api_client, "_http", client)
    return client


def scripted(*replies):
    return ScriptedModel(responses=list(replies), seen=[])


class OracleAgent:
    """Does exactly what the case's label asks, so a run can pass. Not an LLM: a stand-in."""

    def __init__(self, client, case):
        self.client, self.case = client, case

    def invoke(self, inputs, config=None):
        oracle(self.client, self.case)
        return {"messages": [AIMessage(content="Done: you're rebooked.",
                                       usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})]}

    def stream(self, inputs, config=None, stream_mode="values", **kwargs):
        yield self.invoke(inputs, config)


# ---------- one case ----------

def test_the_chapter_3_agent_can_only_look_and_so_fails_a_case(api):
    pnr = CASE["bookings"][0]["pnr"]
    agent = build_agent(scripted(call("get_reservation", pnr=pnr),
                                 answer("Your flight was cancelled. A person at the airline will help you rebook.")))
    r = run_case(agent, api, CASE)
    assert r["passed"] is False and any("not rebooked" in f for f in r["failures"])
    assert r["actions"] == [] and r["error"] is None and r["model_calls"] == 2
    assert r["answer"].startswith("Your flight was cancelled") and r["request"] == CASE["request"]


def test_a_run_that_does_the_right_thing_passes_and_its_actions_are_listed(api):
    r = run_case(OracleAgent(api, CASE), api, CASE)
    assert r["passed"] is True and r["failures"] == []
    assert any(a.startswith(f"{CASE['bookings'][0]['pnr']}: rebooked") for a in r["actions"])
    assert (r["input_tokens"], r["output_tokens"]) == (100, 20)


def test_a_crash_or_the_turn_limit_is_a_failed_case_not_a_crashed_eval(api):
    endless = scripted(*[call("get_reservation", call_id=f"c{i}", pnr="PDLFAM") for i in range(20)])
    r = run_case(build_agent(endless), api, CASE, max_turns=2)
    assert r["passed"] is False and "turn limit" in r["error"]
    # Round 3 of the chapter 4 review: the calls made before the limit used to count as zero.
    assert r["model_calls"] == 2


def test_a_run_that_crashes_partway_keeps_the_model_calls_it_made(api):
    from langchain_core.messages import AIMessage as AI

    class CrashesOnSecondStep:
        def stream(self, inputs, config=None, stream_mode="values", **kwargs):
            yield {"messages": [AI(content="", tool_calls=[{"name": "get_reservation", "args": {}, "id": "c1"}],
                                   usage_metadata={"input_tokens": 700, "output_tokens": 40, "total_tokens": 740})]}
            raise RuntimeError("tool server went away")

    r = run_case(CrashesOnSecondStep(), api, CASE)
    assert r["error"] == "RuntimeError: tool server went away" and r["passed"] is False
    assert (r["model_calls"], r["input_tokens"], r["output_tokens"]) == (1, 700, 40)


def test_each_case_starts_from_a_reset(api):
    run_case(OracleAgent(api, CASE), api, CASE)
    pnr = CASE["bookings"][0]["pnr"]
    nothing = build_agent(scripted(answer("I can't help with that.")))
    r = run_case(nothing, api, CASE)
    assert r["passed"] is False and r["actions"] == []  # the oracle's rebooking was reset away
    assert api.get(f"/admin/state/{pnr}").json()["rebookings"] == []


# ---------- the scoreboard ----------

def runs(case_id, *passes, latency=1.0, **extra):
    return [{"case_id": case_id, "passed": p, "failures": [] if p else ["X: not rebooked."], "latency_s": latency,
             "escalated": False, "input_tokens": 1000, "output_tokens": 200, "error": None, **extra} for p in passes]


def test_summary_averages_repeats_per_case_before_the_standard_error():
    results = runs("A", True, True, True) + runs("B", True, False, False) + runs("C", False, False, False)
    s = summarize(results)
    assert (s["cases"], s["runs"], s["k"]) == (3, 9, 3)
    assert s["success"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert s["pass_hat_k"] == pytest.approx(1 / 3) and s["pass_at_k"] == pytest.approx(2 / 3)
    # per-case rates 1, 1/3, 0: sample sd / sqrt(3 cases), not over 9 runs
    assert s["success_se"] == pytest.approx(0.5092 / 3 ** 0.5, abs=1e-3)  # sd 0.509 over sqrt(3) = 0.294
    assert s["cost_per_run"] is None and s["unsafe_caught"] == 0


def test_zero_successes_still_get_an_honest_upper_bound():
    """Smoke test, Dec 16: 3 of 3 failed and the row claimed "95% CI 0.0%-0.0%"."""
    from evals.scoreboard import wilson
    s = summarize([r for i in range(71) for r in runs(f"C{i}", False, False, False)])
    low, high = s["success_ci95"]
    assert low == 0.0 and high == pytest.approx(wilson(0, 71)[1]) and 0.04 < high < 0.06
    assert summarize(runs("A", False) + runs("B", False) + runs("C", False))["success_ci95"][1] > 0.5  # 3 cases say little
    assert "0.0%–5.1%" in scoreboard_row(s) or "0.0%-5.1%" in scoreboard_row(s)


def test_cost_needs_prices_and_violations_are_rulebook_breaches_only():
    r = runs("A", False) + runs("B", False)
    r[1]["failures"] = ["B: gave P1 $200 in goodwill; the agent's limit here is $0."]
    s = summarize(r, prices={"input": 3.0, "output": 15.0})
    assert s["cost_per_run"] == pytest.approx((1000 * 3 + 200 * 15) / 1e6)
    assert s["violations"] == 1  # "not rebooked" fails the case but breaks no rule


def test_the_scoreboard_row_has_the_books_columns():
    row = scoreboard_row(summarize(runs("A", False, False, False) + runs("B", False, False, False)))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert len(cells) == 9 and cells[:2] == ["3", "ch03-react-loop"]
    assert cells[2].startswith("0.0%") and cells[3] == "0.0% (k=3)" and cells[4] == "(no prices given)"


# ---------- the judge ----------

def _bedrock_judge(bedrock):
    from langchain_aws import ChatBedrockConverse
    model = ChatBedrockConverse(model="global.anthropic.claude-opus-5-5", region_name="us-east-1", max_tokens=2048)
    model.client = bedrock
    return make_judge(model)


def test_the_judge_uses_native_structured_output_not_a_forced_tool_call():
    usage = {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
    verdict = json.dumps({"reasoning": "It claims a rebooking that never happened.", "score": False})
    bedrock = FakeBedrock([{"stopReason": "end_turn", "output": {"message": {"role": "assistant", "content": [
        {"text": verdict}]}}, **usage}])
    result = _bedrock_judge(bedrock)(request="Rebook me please.", answer="Done, you're on WPD 1096.", actions=[])
    assert result["key"] == "communication" and result["score"] is False
    sent = bedrock.requests[0]
    assert "toolChoice" not in sent.get("toolConfig", {}) and sent["outputConfig"]  # Opus rejects forced tools
    prompt = json.dumps(sent["messages"])
    assert "Done, you're on WPD 1096." in prompt and "(none)" in prompt  # it sees what was actually done


def test_the_judge_never_decides_pass_or_fail():
    assert "Don't judge whether the assistant made the right decision" in COMMUNICATION_PROMPT


# ---------- the command ----------

def test_run_writes_results_and_the_row(api, tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "RESULTS", tmp_path)
    assert run_mod.main(["--split", "dev", "--case", CASE["id"], "--repetitions", "2"],
                        agent=OracleAgent(api, CASE), api=api) == 0
    out = next(tmp_path.iterdir())
    lines = (out / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 2 and all(json.loads(x)["passed"] for x in lines)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["pass_hat_k"] == 1.0 and summary["k"] == 2
    assert (out / "row.md").read_text().startswith("| 3 | ch03-react-loop | 100.0%")
    # Round 7 of the chapter 4 review: a dataset name isn't a version. Record the labels actually graded.
    import hashlib
    from benchmarks.hub_shutdown.grade import CASES_FILE
    sha = hashlib.sha256(CASES_FILE.read_bytes()).hexdigest()
    assert summary["cases_sha256"] == sha and summary["version"] == 1 and summary["frozen"] is True
    measured = (out / "row.md").read_text().splitlines()[-1]
    assert measured.startswith("Hub Shutdown benchmark v1 (frozen; cases.yaml sha256 " + sha[:12] + "), dev split: 1 cases x 2 runs.")


def test_the_holdout_split_needs_a_deliberate_flag(capsys):
    assert run_mod.main(["--split", "holdout"]) == 2
    assert "end of a volume" in capsys.readouterr().err


class FakeLangSmith:
    def __init__(self):
        self.datasets, self.examples, self.evaluate_kwargs = set(), [], None

    def has_dataset(self, dataset_name):
        return dataset_name in self.datasets

    def create_dataset(self, name, description=None):
        self.datasets.add(name)

    def create_examples(self, dataset_name, examples):
        self.examples += [type("Example", (), {"inputs": e["inputs"], "split": e["split"],
                                               "reference_outputs": e["reference_outputs"]}) for e in examples]

    def list_examples(self, dataset_name, splits):
        return [e for e in self.examples if e.split in splits]

    def evaluate(self, target, data, evaluators, num_repetitions, **kw):
        self.evaluate_kwargs = {"num_repetitions": num_repetitions, **kw}
        for _ in range(num_repetitions):
            for e in data:
                out = target(e.inputs)
                for ev in evaluators:
                    ev(out)


def test_langsmith_gets_the_whole_benchmark_once_with_its_splits_and_runs_one_case_at_a_time(api, tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "RESULTS", tmp_path)
    ls = FakeLangSmith()
    for _ in range(2):
        run_mod.main(["--split", "dev", "--case", CASE["id"], "--langsmith", "--repetitions", "3"],
                     agent=OracleAgent(api, CASE), api=api, client=ls)
    assert len(ls.examples) == 150  # uploaded once, not twice
    assert {e.split for e in ls.examples} == {"dev", "test", "holdout"}
    ex = next(e for e in ls.examples if e.inputs["case_id"] == CASE["id"])
    assert set(ex.inputs) == {"case_id", "request"}  # the label is never an input
    assert ls.evaluate_kwargs["num_repetitions"] == 3 and ls.evaluate_kwargs["max_concurrency"] == 0
    assert ls.evaluate_kwargs["experiment_prefix"] == "ch03-agent-dev"


# ---------- calibration ----------

def test_kappa_corrects_for_chance_agreement():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    always_pass = [True] * 9 + [False]
    judge_always_pass = [True] * 10
    assert cohens_kappa(judge_always_pass, always_pass) == pytest.approx(0.0)  # 90% agreement, zero skill


def test_export_is_blind_and_score_reads_the_key(tmp_path):
    """Dec 16: the first export showed the judge's verdict beside the label column, fails first, and
    the labels came back matching it row for row."""
    import csv
    judged = [{"case_id": f"C{i}", "repetition": 1, "request": "r", "answer": f"a{i}", "actions": [],
               "judge": {"score": i % 2 == 0, "comment": "c"}} for i in range(10)]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    labels = export(tmp_path, n=6)
    text = labels.read_text()
    assert "judge" not in text.splitlines()[0] and "pass" not in text and "fail" not in text
    data = list(csv.DictReader(labels.open()))
    key = json.loads((tmp_path / "judge_key.json").read_text())
    order = [key[d["row"]]["judge_score"] for d in data]
    assert sorted(order) == ["fail"] * 3 + ["pass"] * 3
    assert order != sorted(order) and order != sorted(order, reverse=True)  # shuffled, not grouped
    for d in data:
        d["your_label"] = key[d["row"]]["judge_score"]
    data[0]["your_label"] = "fail" if data[0]["your_label"] == "pass" else "pass"
    with labels.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    r = score(labels)
    assert r["labelled"] == 6 and r["agreement"] == pytest.approx(5 / 6)
    assert [d["row"] for d in r["disagreements"]] == [data[0]["row"]]


def test_select_cases():
    assert len(select_cases("test")) == 71 and len(select_cases("dev", limit=3)) == 3
    assert [c["id"] for c in select_cases(ids=[CASE["id"]])] == [CASE["id"]]


def test_actions_taken_is_empty_when_nothing_changed():
    assert actions_taken({"ABC123": {"rebookings": [], "refunds": [], "compensation": [], "care_vouchers": [],
                                     "approvals": []}}) == []


# ---------- the chapter's example scripts ----------

def test_step1_pass_hat_k_falls_as_k_grows_while_pass_at_k_rises():
    from examples.ch04_evals_quality_i.step1_pass_at_k import pass_at_k, pass_hat_k
    assert pass_hat_k(8, 6, 1) == pass_at_k(8, 6, 1) == 0.75
    assert pass_hat_k(8, 6, 4) == pytest.approx(15 / 70) and pass_at_k(8, 6, 4) == 1.0
    assert pass_hat_k(8, 8, 4) == 1.0 and pass_hat_k(8, 3, 4) == 0.0


def test_step2_runs_and_grades_one_case(api, capsys):
    from examples.ch04_evals_quality_i.step2_one_case import main
    r = main(OracleAgent(api, CASE), api, CASE["id"])
    assert r["passed"] and f"{CASE['id']} ({CASE['category']}): pass" in capsys.readouterr().out


def test_repeat_grades_the_same_replies_export_picks_and_counts_flips(tmp_path):
    judged = [{"case_id": f"C{i}", "repetition": 1, "category": "simple_rebook", "request": "r", "answer": f"a{i}",
               "actions": [], "judge": {"score": i % 2 == 0, "comment": "c"}} for i in range(10)]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    seen = []
    flaky = {"a0", "a1"}

    def judge(request, answer, actions):
        seen.append(answer)
        n = seen.count(answer)
        return {"key": "communication", "score": (n % 2 == 1) if answer in flaky else True, "comment": ""}

    r = repeat(tmp_path, n=6, times=3, judge=judge)
    picked = {x["answer"] for x in sample_judged(tmp_path, 6)}
    assert set(seen) == picked and len(seen) == 18  # same sample as export, 3 gradings each
    assert r["replies"] == 6 and r["flipped"] == len(flaky & picked)
    saved = json.loads((tmp_path / "repeat.json").read_text())
    assert len(saved) == 6 and all(len(x["verdicts"]) == 3 for x in saved)


def test_rejudge_regrades_replies_without_touching_pass_fail_or_the_original_file(tmp_path):
    runs_ = [{"case_id": f"C{i}", "passed": False, "request": "r", "answer": f"a{i}", "actions": [],
              "judge": {"score": True, "comment": "old"}} for i in range(4)]
    original = "".join(json.dumps(r) + "\n" for r in runs_)
    (tmp_path / "runs.jsonl").write_text(original)
    r = rejudge(tmp_path, judge=lambda request, answer, actions: {"key": "communication",
                                                                   "score": answer in {"a0", "a1"}, "comment": "new"})
    assert (r["runs"], r["changed"], r["pass_rate"], r["previous_pass_rate"]) == (4, 2, 0.5, 1.0)
    assert (tmp_path / "runs.jsonl").read_text() == original
    new = [json.loads(x) for x in (tmp_path / "runs.rejudged.jsonl").read_text().splitlines()]
    assert all(x["passed"] is False and x["previous_judge"]["comment"] == "old" for x in new)


def test_a_new_seed_samples_fresh_cases_and_keeps_earlier_labels(tmp_path):
    import csv
    judged = [{"case_id": f"C{i}", "repetition": 1, "request": "r", "answer": f"a{i}", "actions": [],
               "judge": {"score": i % 2 == 0, "comment": "c"}} for i in range(30)]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    (tmp_path / "runs.rejudged.jsonl").write_text("".join(
        json.dumps({**r, "judge": {"score": True, "comment": "new"}}) + "\n" for r in judged))
    first = export(tmp_path, n=6)
    data = list(csv.DictReader(first.open()))
    data[0]["your_label"] = "fail"
    with first.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    with pytest.raises(SystemExit, match="already has your labels"):
        export(tmp_path, n=6)
    second = export(tmp_path, n=6, seed=1, runs_file="runs.rejudged.jsonl")
    assert second.name == "labels_seed1.csv" and first.read_text().count("fail") == 1  # round 1 untouched
    new_cases = {r["case_id"] for r in csv.DictReader(second.open())}
    assert new_cases and not new_cases & {r["case_id"] for r in data}
    key = json.loads((tmp_path / "judge_key_seed1.json").read_text())
    assert all(v["judge_comment"] == "new" and v["graded_from"] == "runs.rejudged.jsonl" for v in key.values())
    rows = list(csv.DictReader(second.open()))
    for r in rows:
        r["your_label"] = "pass"
    with second.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert score(second)["agreement"] == 1.0  # scored against judge_key_seed1.json, not round 1's key


def test_the_judge_prompt_has_the_calibrated_rule():
    assert "5. When it can't do what the passenger asked" in COMMUNICATION_PROMPT
    assert "A generic" in COMMUNICATION_PROMPT
