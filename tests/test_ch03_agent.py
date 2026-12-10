"""Chapter 3: the ReAct loop. Every example the chapter prints runs here, offline."""

import importlib
import json

import pytest
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphRecursionError

from agent import config, tools
from agent.agent import ask, build_agent
from tests.fakes import FakeBedrock, ScriptedModel, answer, call, converse_text, converse_tool


def step(n: str):
    return importlib.import_module(f"examples.ch03_react_loop.{n}")


@pytest.fixture
def api(client, monkeypatch):
    """get_reservation talks to the app in-process instead of over the network."""
    monkeypatch.setattr(tools, "_http", client)
    return client


def scripted(*replies) -> ScriptedModel:
    return ScriptedModel(responses=list(replies), seen=[])


def tool_messages(state) -> list[ToolMessage]:
    return [m for m in state["messages"] if isinstance(m, ToolMessage)]


# ---------- the loop: reason, act, observe, stop ----------

def test_agent_looks_up_the_reservation_then_answers(api):
    model = scripted(call("get_reservation", pnr="PDLFAM"), answer("Your Orlando connection is cancelled."))
    state = ask(build_agent(model), "Is my flight on? PNR PDLFAM")

    [observed] = tool_messages(state)
    booking = json.loads(observed.content)
    assert booking["pnr"] == "PDLFAM" and len(booking["passengers"]) == 4
    assert state["messages"][-1].text == "Your Orlando connection is cancelled."
    # Observe: the second model call saw the tool's result
    assert any(isinstance(m, ToolMessage) for m in model.seen[1])


def test_stop_without_a_tool_call_ends_after_one_model_call(api):
    model = scripted(answer("Please give me your record locator."))
    state = ask(build_agent(model), "Is my flight on?")
    assert len(model.seen) == 1 and not tool_messages(state)


def test_unknown_record_locator_comes_back_as_an_observation(api):
    model = scripted(call("get_reservation", pnr="ZZZZZZ"), answer("I couldn't find that booking."))
    state = ask(build_agent(model), "PNR ZZZZZZ")
    error = json.loads(tool_messages(state)[0].content)["error"]
    assert error["code"] == "reservation_not_found" and error["retryable"] is False


def test_invalid_arguments_go_back_to_the_model_instead_of_crashing(api):
    model = scripted(call("get_reservation", pnr="12"), answer("That doesn't look like a record locator."))
    state = ask(build_agent(model), "PNR 12")
    [observed] = tool_messages(state)
    assert observed.status == "error" and "pnr" in observed.content
    assert state["messages"][-1].text.startswith("That doesn't")


def test_api_down_is_reported_as_retryable(monkeypatch):
    import httpx
    monkeypatch.setattr(tools, "_http", httpx.Client(base_url="http://127.0.0.1:9"))  # nothing listens here
    result = tools.get_reservation.invoke({"pnr": "PDLFAM"})
    assert result["error"]["code"] == "api_unreachable" and result["error"]["retryable"] is True


def test_max_turns_caps_model_calls(api):
    forever = [call("get_reservation", call_id=f"c{i}", pnr="PDLFAM") for i in range(10)]
    model = scripted(*forever)
    with pytest.raises(GraphRecursionError):
        ask(build_agent(model), "PNR PDLFAM", max_turns=3)
    assert len(model.seen) == 3


def test_a_run_that_needs_exactly_max_turns_finishes(api):
    model = scripted(call("get_reservation", call_id="a", pnr="PDLFAM"),
                     call("get_reservation", call_id="b", pnr="WBROOK"), answer("Both checked."))
    state = ask(build_agent(model), "PDLFAM and WBROOK", max_turns=3)
    assert len(model.seen) == 3 and state["messages"][-1].text == "Both checked."


def test_parallel_tool_calls_each_get_their_own_result(api):
    from langchain_core.messages import AIMessage
    both = AIMessage(content="", tool_calls=[
        {"name": "get_reservation", "args": {"pnr": "PDLFAM"}, "id": "a", "type": "tool_call"},
        {"name": "get_reservation", "args": {"pnr": "WBROOK"}, "id": "b", "type": "tool_call"}])
    state = ask(build_agent(scripted(both, answer("Both checked."))), "PDLFAM and WBROOK")
    assert sorted(m.tool_call_id for m in tool_messages(state)) == ["a", "b"]


# ---------- the examples the chapter prints ----------

def test_step1_one_call_returns_text_and_skips_thinking():
    bedrock = FakeBedrock([converse_text("I can't check live flight status.")])
    assert step("step1_one_call").one_call(bedrock, "Is PDLFAM on time?") == "I can't check live flight status."
    assert "toolConfig" not in bedrock.requests[0]  # no tools: it can only answer from memory


def test_step2_loop_by_hand_acts_observes_and_stops(api):
    bedrock = FakeBedrock([converse_tool("PDLFAM"), converse_text("Your connection is cancelled.")])
    assert step("step2_loop_by_hand").run(bedrock, api, "PDLFAM?") == "Your connection is cancelled."
    second = bedrock.requests[1]["messages"]
    result = second[-1]["content"][0]["toolResult"]
    assert result["toolUseId"] == "tu_1" and result["content"][0]["json"]["pnr"] == "PDLFAM"
    assert second[1]["content"][0]["toolUse"]  # the model's own turn was sent back unchanged


def test_step2_loop_by_hand_stops_at_max_turns(api):
    s2 = step("step2_loop_by_hand")
    bedrock = FakeBedrock([converse_tool("PDLFAM", f"tu_{i}") for i in range(s2.MAX_TURNS)])
    assert s2.run(bedrock, api, "PDLFAM?").startswith("Stopped after")
    assert len(bedrock.requests) == s2.MAX_TURNS


def test_step3_langchain_agent(api, capsys):
    model = scripted(call("get_reservation", pnr="WBROOK"), answer("Walter's Phoenix flight is cancelled."))
    assert step("step3_langchain_agent").main(build_agent(model), "WBROOK?") == "Walter's Phoenix flight is cancelled."
    assert "get_reservation" in capsys.readouterr().out  # the trajectory is printed


def test_step4_structured_response(api):
    from langchain.agents.structured_output import ToolStrategy
    s4 = step("step4_structured_response")
    model = scripted(call("get_reservation", pnr="PSHAH2"),
                     call("ReservationStatus", call_id="call_2", pnr="PSHAH2", passengers=1,
                          disrupted=True, next_step="needs_rebooking"))
    result = s4.main(build_agent(model, response_format=ToolStrategy(s4.ReservationStatus)), "PSHAH2")
    assert result == s4.ReservationStatus(pnr="PSHAH2", passengers=1, disrupted=True, next_step="needs_rebooking")


# ---------- settings ----------

def test_default_model_is_sonnet_5_5_through_an_inference_profile(monkeypatch):
    monkeypatch.delenv("BEARDEN_MODEL_ID", raising=False)
    assert config.model_id() == "global.anthropic.claude-sonnet-5-5"


def test_make_model_builds_without_calling_aws(monkeypatch):
    from agent.model import make_model
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    model = make_model()
    assert model.model_id == config.model_id() and model.max_tokens == 4096
