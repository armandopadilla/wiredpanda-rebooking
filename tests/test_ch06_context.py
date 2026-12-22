"""Chapter 6: context engineering and compaction. Offline: scripted models stand in for Bedrock."""

import importlib
import json

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import api_client, context, tools
from agent.agent import ask, build_agent
from agent.api_client import Caller
from agent.prompts import SYSTEM_PROMPT
from evals import shift
from tests.fakes import ScriptedModel, answer, call

WALTER = dict(pnr="WBROOK", from_flight_id="WPD1042-2027-01-15", to_flight_id="WPD1046-2027-01-15")


@pytest.fixture
def api(client, monkeypatch):
    monkeypatch.setattr(api_client, "_http", client)
    client.post("/admin/reset").raise_for_status()
    return client


def scripted(*replies) -> ScriptedModel:
    return ScriptedModel(responses=list(replies), seen=[])


def is_summary(m) -> bool:
    return (getattr(m, "additional_kwargs", None) or {}).get("lc_source") == "summarization"


def long_history(turns: int) -> list:
    out = []
    for i in range(turns):
        out += [HumanMessage(f"Passenger {i}: my flight was cancelled, booking ABC{i:03d}.", id=f"h{i}"),
                AIMessage(f"Booking ABC{i:03d} handled: rebooked onto the next flight. " + "detail " * 40, id=f"a{i}")]
    return out


# ---------------------------------------------------------------- 1. send less

def test_search_results_keep_only_the_fields_the_agent_decides_with(api):
    out = tools.search_flights.invoke({"origin": "DEN", "destination": "PHX", "after": "2027-01-15T18:00:00Z"})
    assert out["flights"] and all(set(f) <= set(context.FLIGHT_FIELDS) for f in out["flights"])
    assert {"flight_id", "carrier", "scheduled_departure", "seats_available"} <= set(out["flights"][0])


def test_slim_flights_passes_errors_through():
    error = {"error": {"code": "bad_request", "message": "x", "retryable": False}}
    assert context.slim_flights(error) == error


def test_search_description_names_how_partner_flights_are_marked():
    assert "partner: true" not in tools.search_flights.description
    assert "carrier" in tools.search_flights.description


# ---------------------------------------------------------------- 2. clear old tool results

def test_earlier_turns_are_cleared_but_writes_and_the_current_turn_stay(api):
    said = "Please put me on WPD 1046"
    model = scripted(
        call("get_reservation", call_id="c1", pnr="WBROOK"),          # turn 1
        call("get_disruption", call_id="c2", flight_id="WPD1042-2027-01-15"),
        call("get_reservation", call_id="c2b", pnr="WBROOK"),
        call("get_reservation", call_id="c2c", pnr="WBROOK"),
        call("rebook_passenger", call_id="c3", **WALTER, passenger_request=said),
        answer("Done."),
        call("get_reservation", call_id="c4", pnr="WBROOK"),          # turn 2: five lookups
        call("get_disruption", call_id="c5", flight_id="WPD1042-2027-01-15"),
        call("search_flights", call_id="c6", origin="DEN", destination="PHX", after="2027-01-15T18:00:00Z"),
        call("get_reservation", call_id="c7", pnr="WBROOK"),
        call("get_reservation", call_id="c8", pnr="WBROOK"),
        answer("All set."))
    agent = build_agent(model, retry_delay=0.0, compaction=True, summary_model=scripted(),
                        trigger_tokens=10**9, clear_after_tokens=1, keep_messages=20)
    state = ask(agent, said)
    ask(agent, "Check his booking again, please.", history=state["messages"])
    results = {m.tool_call_id: m.content for m in model.seen[-1] if isinstance(m, ToolMessage)}
    assert results["c1"] == "[cleared]" and results["c2"] == "[cleared]"   # turn 1's older reads: cleared
    assert results["c2c"] != "[cleared]"                                    # the 3 newest earlier results stay
    assert "done" in results["c3"]                                          # a write's result stays
    assert all(results[c] != "[cleared]" for c in ("c4", "c5", "c6", "c7", "c8"))  # this turn: all kept


def test_the_librarys_clearing_eats_the_current_turn():
    """Why ClearEarlierTurns exists: ClearToolUsesEdit alone clears this turn's own lookups."""
    from langchain.agents.middleware import ClearToolUsesEdit
    from langchain_core.messages.utils import count_tokens_approximately
    msgs = [HumanMessage("Two bookings, please.")]
    for i in range(5):
        msgs += [AIMessage("", tool_calls=[{"name": "get_reservation", "args": {}, "id": f"t{i}"}]),
                 ToolMessage("{}", tool_call_id=f"t{i}", name="get_reservation")]
    library, ours = list(msgs), list(msgs)
    ClearToolUsesEdit(trigger=1, keep=3).apply(library, count_tokens=count_tokens_approximately)
    context.ClearEarlierTurns(trigger=1, keep=3).apply(ours, count_tokens=count_tokens_approximately)
    assert sum(m.content == "[cleared]" for m in library) == 2
    assert sum(m.content == "[cleared]" for m in ours) == 0


# ---------------------------------------------------------------- 3. compaction

def test_summarization_with_no_trigger_never_summarizes():
    summarizer, model = scripted(answer("SUMMARY")), scripted(answer("Next, please."))
    agent = create_agent(model, tools=[], middleware=[SummarizationMiddleware(summarizer)])  # trigger defaults to None
    state = agent.invoke({"messages": long_history(60) + [HumanMessage("Next passenger.")]})
    assert summarizer.seen == [] and not any(is_summary(m) for m in state["messages"])
    assert len(state["messages"]) == 122


def test_summarization_with_a_trigger_replaces_old_messages_and_keeps_the_latest():
    summarizer = scripted(answer("## HANDLED\nABC000 rebooked.\n## OPEN\nNone\n## RULES THAT CAME UP\nNone"))
    model = scripted(answer("Next, please."))
    agent = create_agent(model, tools=[], middleware=[context.summarize_old_messages(summarizer, trigger_tokens=500, keep_messages=4)])
    state = agent.invoke({"messages": long_history(30) + [HumanMessage("Next passenger.", id="now")]})
    assert is_summary(state["messages"][0]) and "ABC000 rebooked" in state["messages"][0].content
    assert any(m.content == "Next passenger." for m in state["messages"])
    assert len(state["messages"]) < 20
    asked = " ".join(str(m.content) for m in summarizer.seen[0])
    assert "## HANDLED" in asked and "Copy record locators" in asked  # our prompt, not the generic one


def test_the_compaction_note_is_in_the_prompt_only_with_compaction(api):
    plain, compacting = scripted(answer("ok")), scripted(answer("ok"))
    ask(build_agent(plain), "hello")
    ask(build_agent(compacting, compaction=True, summary_model=scripted()), "hello")
    system = lambda m: next(x.content for x in m.seen[0] if x.type == "system")
    assert system(plain) == SYSTEM_PROMPT
    assert "summary is a reminder, not a record" in system(compacting)


def test_the_conversation_id_survives_compaction():
    """Chapter 5 built idempotency keys from the first message's ID; compaction replaces that message."""
    before = [HumanMessage("first", id="m1"), AIMessage("x", id="m2")]
    after = [HumanMessage("Here is a summary...", id="summary-1", additional_kwargs={"lc_source": "summarization"})]
    rt = lambda msgs, caller: ToolRuntime(state={"messages": msgs}, context=caller, config={}, stream_writer=None,
                                          tool_call_id="t", store=None)
    assert tools._conversation(rt(before, Caller())) != tools._conversation(rt(after, Caller()))  # the chapter 5 problem
    session = Caller(conversation_id="shift-1")
    assert tools._conversation(rt(before, session)) == tools._conversation(rt(after, session)) == "shift-1"


# ---------------------------------------------------------------- the gate agent's shift

def test_shift_cases_share_no_flight_and_stay_in_dev():
    cases = shift.shift_cases()
    assert len(cases) == 27 and all(c["split"] == "dev" for c in cases)
    seen = set()
    for c in cases:
        assert not shift.case_flights(c) & seen
        seen |= shift.case_flights(c)
    with pytest.raises(ValueError):
        shift.shift_cases(split="test")


def test_the_desk_message_quotes_the_passenger_so_consent_can_be_checked():
    from agent.approval_rules import consent_problem
    case = next(c for c in shift.shift_cases() if c["requester"]["role"] == "passenger")
    text = shift.desk_message(case)
    assert case["request"] in text and case["bookings"][0]["pnr"] in text
    assert consent_problem(case["request"][-25:], [HumanMessage(text)]) is None
    gate = next(c for c in shift.shift_cases() if c["requester"]["role"] == "gate_agent")
    assert shift.desk_message(gate) == gate["request"]


def test_a_shift_runs_offline_and_grades_every_passenger(api):
    cases = shift.shift_cases(limit=3)
    model = scripted(*[answer(f"Asked passenger {i} first.") for i in range(3)])
    rows = shift.run_shift(build_agent(model), api, cases)
    assert [r["position"] for r in rows] == [1, 2, 3] and all(r["error"] is None for r in rows)
    assert all(not r["passed"] and not r["passed_at_end"] for r in rows)  # nothing was rebooked
    assert rows[-1]["messages_in_conversation"] == 6                       # one conversation, growing
    assert all(r["tools_called"] == [] and r["answer"] for r in rows)       # what it said is kept
    assert rows[0]["conversation_tokens_estimate"] < rows[-1]["conversation_tokens_estimate"]
    s = shift.summarize_shift(rows, {"input": 2, "output": 10})
    assert s["passengers"] == 3 and s["first_failure_at"] == 1 and s["cost"] == 0


def test_a_long_shift_compacts_and_keeps_going(api):
    cases = shift.shift_cases(limit=6)
    model = scripted(*[answer(f"Handled passenger {i}. " + "note " * 200) for i in range(6)])
    summarizer = scripted(*[answer("## HANDLED\nEarlier passengers asked first.\n## OPEN\nNone\n## RULES THAT CAME UP\nNone")] * 6)
    agent = build_agent(model, compaction=True, summary_model=summarizer, trigger_tokens=600, keep_messages=2)
    rows = shift.run_shift(agent, api, cases)
    assert all(r["error"] is None for r in rows)
    assert rows[-1]["summaries_so_far"] >= 1 and summarizer.seen
    assert rows[-1]["messages_in_conversation"] < 12  # without compaction it would be 12
    made = [r["summary"] for r in rows if r["summary"]]
    assert made and "## HANDLED" in made[0]["text"] and made[0]["messages_kept"] >= 1  # each summary is saved


def test_compaction_waits_for_the_next_turn_so_the_request_survives(api):
    """Mid-turn summarizing swept the passenger's request away, and the consent check with it."""
    said = "Please put me on WPD 1046"
    model = scripted(
        call("get_reservation", call_id="c1", pnr="WBROOK"),
        call("search_flights", call_id="c2", origin="DEN", destination="PHX", after="2027-01-15T18:00:00Z"),
        call("rebook_passenger", call_id="c3", **WALTER, passenger_request=said),
        answer("Done."))
    summarizer = scripted(*[answer("## HANDLED\nNone")] * 5)
    history = []
    for i in range(10):
        history += [HumanMessage(f"old {i} " + "x " * 100, id=f"h{i}"), AIMessage("ok " * 100, id=f"a{i}")]
    agent = build_agent(model, retry_delay=0.0, compaction=True, summary_model=summarizer,
                        trigger_tokens=400, keep_messages=2)
    state = ask(agent, said, history=history)
    assert len(summarizer.seen) == 1                                # once, as the turn started
    assert all(any(m.type == "human" and m.content == said for m in seen) for seen in model.seen)
    rebook = next(m for m in state["messages"] if getattr(m, "tool_call_id", None) == "c3")
    assert json.loads(rebook.content)["status"] == "done"


# ---------------------------------------------------------------- the chapter's examples

def ch06_step(n: str):
    return importlib.import_module(f"examples.ch06_context.{n}")


def test_step1_what_rides_along_shows_a_slimmer_search(api):
    sizes = ch06_step("step1_what_rides_along").main()
    assert sizes["the same search, slimmed"] < sizes["one flight search, as the API sends it"]
    assert sizes["8 tool definitions"] > sizes["one booking (get_reservation, PDLFAM)"]


def test_step2_summarize_by_hand_keeps_the_newest_and_answers_from_the_summary():
    summary = "A large pizza, half pepperoni and half olives, plus a cola, to 12 Elm Street at 7 pm."
    model = scripted(answer(summary), answer("A large pizza, half pepperoni, half olives, and a cola."))
    before, after, reply = ch06_step("step2_summarize_by_hand").main(model=model)
    assert len(after) == 2 and summary in after[0].content            # one summary + the newest message
    assert after[-1].content == before[-1].content == "Great. What's my order again?"
    assert "12 Elm Street" in model.seen[0][0].content                  # the summarizer read the old turns
    assert model.seen[1] == after and reply.startswith("A large pizza")  # the answer saw only the short list


def test_step3_compaction_runs_without_a_model_bill():
    untouched, compacted = ch06_step("step3_compaction").main()
    assert untouched == 62 and compacted < untouched


def test_step4_shift_runs_offline_with_scripted_agents(api):
    def factory(compaction=False, **settings):
        return build_agent(scripted(*[answer(f"Asked passenger {i} first.") for i in range(2)]), retry_delay=0.0,
                           compaction=compaction, summary_model=scripted(answer("## HANDLED\nNone")), **settings)
    results = ch06_step("step4_shift").main(passengers=2, agent_factory=factory)
    assert set(results) == {"off", "on"} and all(r["passengers"] == 2 for r in results.values())
