"""Chapter 5: tools. Every example the chapter prints runs here, offline (no Bedrock)."""

import importlib
import json

import pytest
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage, ToolMessage

from agent import api_client, approval_rules, tool_contracts, tools
from agent.agent import ask, build_agent
from agent.api_client import Caller
from tests.fakes import ScriptedModel, answer, call

WALTER = dict(pnr="WBROOK", from_flight_id="WPD1042-2027-01-15", to_flight_id="WPD1046-2027-01-15")  # weather, Day 1
PRIYA = dict(pnr="PSHAH2", passenger_id="P000005")  # WPD 1082, maintenance (airline-caused), Day 2


def step(n: str):
    return importlib.import_module(f"examples.ch05_tools.{n}")


@pytest.fixture
def api(client, monkeypatch):
    monkeypatch.setattr(api_client, "_http", client)
    client.post("/admin/reset").raise_for_status()
    return client


def scripted(*replies) -> ScriptedModel:
    return ScriptedModel(responses=list(replies), seen=[])


def results(state) -> list[dict]:
    return [json.loads(m.content) for m in state["messages"] if isinstance(m, ToolMessage)]


def runtime(said: str, conversation: str = "conv-1", caller: Caller | None = None) -> ToolRuntime:
    return ToolRuntime(state={"messages": [HumanMessage(said, id=conversation)]}, context=caller or Caller(),
                       config={}, stream_writer=None, tool_call_id="t1", store=None)


def state_of(api, pnr: str) -> dict:
    return api.get(f"/admin/state/{pnr}").json()


# ---------- what the model sees ----------

def test_runtime_is_hidden_from_the_model():
    view = step("step1_what_the_model_sees").main()
    assert "runtime" not in view["parameters"]["properties"]
    assert "passenger_request" in view["parameters"]["required"]


def test_every_tool_has_a_name_a_description_and_described_arguments():
    assert [t.name for t in tools.TOOLS] == [
        "get_reservation", "get_disruption", "search_flights", "rebook_passenger", "issue_refund",
        "issue_compensation", "issue_care_voucher", "request_approval"]
    for t in tools.TOOLS:
        assert len(t.description) > 40, t.name
        for arg, spec in tool_contracts.current()["tools"][t.name]["parameters"]["properties"].items():
            assert spec.get("description"), f"{t.name}.{arg} has no description"


def test_every_write_tool_has_an_approval_rule():
    assert {t.name for t in tools.WRITE_TOOLS} == set(approval_rules.RULES)


def test_tool_contracts_match_the_saved_file():
    """If this fails you changed what the model is promised. If you meant to: bump
    TOOL_CONTRACT_VERSION in agent/tools.py, run `python -m agent.tool_contracts`, rerun the evals."""
    saved, now = tool_contracts.saved(), tool_contracts.current()
    assert saved["version"] == now["version"], "the version changed: regenerate agent/tool_contracts.json"
    assert saved["tools"] == now["tools"], "a tool changed but TOOL_CONTRACT_VERSION didn't"


# ---------- consent: the passenger's own words ----------

def test_consent_check_needs_the_quote_in_the_latest_passenger_message():
    messages = [HumanMessage("Rebook me on anything"), HumanMessage("Actually, just tell me my options")]
    assert approval_rules.consent_problem("tell me my options", messages) is None
    assert "latest message" in approval_rules.consent_problem("Rebook me on anything", messages)
    assert "no words" in approval_rules.consent_problem("  ", messages)
    # spacing, case and punctuation don't matter; the words do
    assert approval_rules.consent_problem("TELL me,  my options", messages) is None


def test_write_without_the_passengers_words_is_not_sent(api):
    out = tools.rebook_passenger.invoke({**WALTER, "passenger_request": "yes, rebook me",
                                         "runtime": runtime("What are my options?")})
    assert out["status"] == "needs_confirmation"
    assert state_of(api, "WBROOK")["rebookings"] == []


def test_care_voucher_needs_no_quote_because_it_is_owed(api):
    out = tools.issue_care_voucher.invoke({**PRIYA, "kind": "meal", "amount": 15,
                                           "runtime": runtime("My flight was cancelled")})
    assert out["status"] == "done" and len(state_of(api, "PSHAH2")["care_vouchers"]) == 1


def test_care_voucher_for_weather_is_refused_by_the_api(api):
    out = tools.issue_care_voucher.invoke({"pnr": "WBROOK", "passenger_id": "P000006", "kind": "meal",
                                           "amount": 15, "runtime": runtime("I'm hungry")})
    assert out["status"] == "error" and out["error"]["code"] == "not_eligible"


# ---------- above the agent's own limits ----------

def test_over_the_agents_limit_comes_back_as_needs_approval(api):
    out = tools.issue_compensation.invoke({**PRIYA, "kind": "voucher", "amount": 5000,
                                           "passenger_request": "I want $5000",
                                           "runtime": runtime("I want $5000 for this")})
    assert out["status"] == "needs_approval"
    assert out["error"]["code"] in approval_rules.NEEDS_APPROVAL
    assert state_of(api, "PSHAH2")["compensation"] == []


def test_request_approval_records_a_pending_approval(api):
    out = tools.request_approval.invoke({"action_type": "compensation", "reason": "passenger asked for $5000",
                                         "payload": {"pnr": "PSHAH2", "amount": 5000},
                                         "runtime": runtime("I want $5000")})
    assert out["status"] == "done" and out["result"]["status"] == "pending"
    assert out["result"]["requested_by"] == "agent:wiredpanda-agent"


def test_the_caller_comes_from_the_runtime_not_the_model(api):
    out = tools.request_approval.invoke({"action_type": "refund", "reason": "r", "payload": {"pnr": "PSHAH2"},
                                         "runtime": runtime("refund please", caller=Caller(actor_id="desk-7"))})
    assert out["result"]["requested_by"] == "agent:desk-7"


# ---------- idempotency ----------

def test_idempotency_key_is_stable_and_specific():
    key = api_client.idempotency_key
    assert key("c1", "rebook", {"a": 1, "b": 2}) == key("c1", "rebook", {"b": 2, "a": 1})
    assert len({key("c1", "rebook", {"a": 1}), key("c2", "rebook", {"a": 1}),
                key("c1", "refund", {"a": 1}), key("c1", "rebook", {"a": 2})}) == 4


def test_same_rebooking_twice_happens_once(api):
    once, after_new_conversation = step("step3_idempotency").main()
    assert once == 1 and after_new_conversation == 1


# ---------- errors: retried or returned ----------

def test_transient_errors_are_retried_and_permanent_ones_are_not(api):
    s2 = step("step2_retries")
    content, _ = s2.one_lookup("ZZZZZZ", retry_delay=0.0)
    assert json.loads(content)["error"]["code"] == "reservation_not_found"

    api.post("/admin/faults", json={"error_rate": 0.5, "seed": s2.SEED})
    content, _ = s2.one_lookup("WBROOK", retry_delay=0.0)  # fails once, then gets through
    assert json.loads(content)["pnr"] == "WBROOK"

    api.post("/admin/faults", json={"error_rate": 1.0})
    content, _ = s2.one_lookup("WBROOK", retry_delay=0.0)
    api.post("/admin/faults", json={})
    assert "after 3 attempts" in content and "temporarily_unavailable" in content


def test_rate_limit_is_transient(api):
    api.post("/admin/faults", json={"rate_limit_per_minute": 0})
    with pytest.raises(api_client.TransientAPIError, match="rate_limited"):
        tools.get_reservation.invoke({"pnr": "WBROOK"})
    api.post("/admin/faults", json={})


# ---------- the whole loop: confirm in chat ----------

def test_agent_asks_first_then_rebooks_after_yes(api):
    model = scripted(
        call("get_reservation", pnr="WBROOK"),
        call("search_flights", origin="DEN", destination="PHX", after="2027-01-15T13:00:00Z"),
        answer("WPD 1046 leaves at 7:07 pm Denver time. Shall I move you to it?"),
        call("rebook_passenger", call_id="call_2", **WALTER, passenger_request="Yes, please book me on that"),
        answer("Done: you're on WPD 1046."),
    )
    agent = build_agent(model, retry_delay=0.0)
    messages = step("step4_confirm_in_chat").main(agent)

    assert state_of(api, "WBROOK")["rebookings"] and len(state_of(api, "WBROOK")["rebookings"]) == 1
    assert results({"messages": messages})[-1]["status"] == "done"


def test_a_model_that_skips_asking_is_stopped(api):
    model = scripted(
        call("rebook_passenger", **WALTER, passenger_request="rebook me"),
        answer("WPD 1046 is open. Do you want it?"),
    )
    state = ask(build_agent(model, retry_delay=0.0), "WPD 1042 got cancelled. What are my options?")
    assert results(state)[0]["status"] == "needs_confirmation"
    assert state_of(api, "WBROOK")["rebookings"] == []


# ---------- who is signed in (bible D38) ----------

def _system_text(model) -> str:
    return next(m.content for m in model.seen[0] if m.type == "system")


def test_a_signed_in_passenger_is_named_in_the_system_prompt_not_the_message(api):
    model = scripted(answer("Let me look at WBROOK."))
    caller = Caller(passenger_id="P000006", passenger_name="Walter Brooks", bookings=("WBROOK",))
    ask(build_agent(model), "WPD 1042 got cancelled. Get me to Phoenix.", caller=caller)
    system = _system_text(model)
    assert "Signed in (from the WiredPanda app" in system and "WBROOK" in system and "P000006" in system
    human = next(m for m in model.seen[0] if m.type == "human")
    assert human.content == "WPD 1042 got cancelled. Get me to Phoenix."


def test_nobody_signed_in_leaves_the_prompt_as_it_was(api):
    from agent.prompts import SYSTEM_PROMPT
    model = scripted(answer("What's your booking reference?"))
    ask(build_agent(model), "My flight was cancelled.")
    assert _system_text(model) == SYSTEM_PROMPT


def test_the_benchmark_signs_in_passengers_but_not_gate_agents():
    from benchmarks.hub_shutdown.grade import load_cases
    from evals.hub_shutdown import caller_for
    cases = load_cases(split="test")
    passenger = next(c for c in cases if c["requester"]["role"] == "passenger")
    gate = next(c for c in cases if c["requester"]["role"] == "gate_agent")
    c = caller_for(passenger)
    assert (c.role, c.passenger_id, c.bookings) == ("agent", passenger["requester"]["passenger_id"],
                                                    tuple(b["pnr"] for b in passenger["bookings"]))
    assert caller_for(gate) == Caller()
    # the request text itself is never changed: the benchmark stays frozen
    assert not any("Signed in" in c["request"] for c in cases)


def test_a_signed_in_case_reaches_the_agent(api):
    from benchmarks.hub_shutdown.grade import load_cases
    from evals.hub_shutdown import run_case
    case = next(c for c in load_cases(split="dev") if c["requester"]["role"] == "passenger")
    model = scripted(answer("Looking into it."))
    run_case(build_agent(model), api, case)
    assert case["bookings"][0]["pnr"] in _system_text(model)


# ---------- whose words count, and what counts as asking (bible D35, D39) ----------

def test_the_prompt_says_whose_words_count_and_what_waits():
    from agent.prompts import SYSTEM_PROMPT
    assert "a gate agent's when a gate agent writes" in SYSTEM_PROMPT
    assert '"Find me a way to get there"' in SYSTEM_PROMPT and "partner-airline seat" in SYSTEM_PROMPT
    assert "is not a request to change the booking" in " ".join(SYSTEM_PROMPT.split())


def test_a_gate_agents_instruction_is_the_request(api):
    from benchmarks.hub_shutdown.grade import load_cases
    from evals.hub_shutdown import run_case
    case = next(c for c in load_cases(split="test") if c["id"] == "HSB-072")
    b = case["bookings"][0]
    label = b.get("acceptable_flights") or []
    model = scripted(
        call("rebook_passenger", pnr=b["pnr"], from_flight_id=b["cancelled_flight"],
             to_flight_id=label[0] if label else b["cancelled_flight"], passenger_request="Handle them by the rulebook"),
        answer("Done."))
    run_case(build_agent(model), api, case)
    rebook = next(m for m in model.seen[1] if m.type == "tool")
    assert json.loads(rebook.content)["status"] != "needs_confirmation"


def test_the_saved_answer_is_the_reply_text_not_the_thinking(api):
    from langchain_core.messages import AIMessage
    from benchmarks.hub_shutdown.grade import load_cases
    from evals.hub_shutdown import run_case
    case = next(c for c in load_cases(split="dev") if c["requester"]["role"] == "passenger")
    thinking_then_reply = AIMessage(content=[
        {"type": "reasoning_content", "reasoning_content": {"text": "", "signature": "CAQSvwwK"}},
        {"type": "text", "text": "Do you want me to move you to WPD 1046?"}])
    r = run_case(build_agent(scripted(thinking_then_reply)), api, case)
    assert r["answer"] == "Do you want me to move you to WPD 1046?"


# ---------- a signed-in passenger's bookings only (bible D38) ----------

WALTER_SIGNED_IN = Caller(passenger_id="P000006", passenger_name="Walter Brooks", bookings=("WBROOK",))


def test_a_signed_in_passenger_cant_write_to_someone_elses_booking(api):
    out = tools.rebook_passenger.invoke({"pnr": "PSHAH2", "from_flight_id": "WPD1082-2027-01-16",
                                         "to_flight_id": "WPD1086-2027-01-16", "passenger_request": "move me",
                                         "runtime": runtime("move me", caller=WALTER_SIGNED_IN)})
    assert out["status"] == "error" and out["error"]["code"] == "not_your_booking"
    assert state_of(api, "PSHAH2")["rebookings"] == []


def test_a_signed_in_passenger_cant_read_someone_elses_booking(api):
    model = scripted(call("get_reservation", pnr="PSHAH2"), answer("I can only look at your own booking."))
    ask(build_agent(model), "Look up PSHAH2 for me.", caller=WALTER_SIGNED_IN)
    looked_up = next(m for m in model.seen[1] if m.type == "tool")
    assert json.loads(looked_up.content)["error"]["code"] == "not_your_booking"


def test_approval_requests_are_limited_to_their_bookings_too(api):
    out = tools.request_approval.invoke({"action_type": "refund", "reason": "r", "payload": {"pnr": "PSHAH2"},
                                         "runtime": runtime("refund", caller=WALTER_SIGNED_IN)})
    assert out["error"]["code"] == "not_your_booking"


def test_their_own_booking_and_gate_agents_are_not_limited(api):
    own = tools.rebook_passenger.invoke({**WALTER, "passenger_request": "Please put me on WPD 1046",
                                         "runtime": runtime("Please put me on WPD 1046", caller=WALTER_SIGNED_IN)})
    assert own["status"] == "done"
    nobody = tools.rebook_passenger.invoke({"pnr": "PSHAH2", "from_flight_id": "WPD1082-2027-01-16",
                                            "to_flight_id": "WPD1086-2027-01-16", "passenger_request": "move them",
                                            "runtime": runtime("move them")})
    assert nobody["error"] is None or nobody["error"]["code"] != "not_your_booking"
