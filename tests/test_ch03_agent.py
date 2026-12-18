"""Chapter 3: the ReAct loop. Every example the chapter prints runs here, offline."""

import importlib
import json

import pytest
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphRecursionError

from agent import api_client, config, tools
from agent.agent import ask, build_agent
from tests.fakes import FakeBedrock, ScriptedModel, answer, call, converse_text, converse_tool


def step(n: str):
    return importlib.import_module(f"examples.ch03_react_loop.{n}")


@pytest.fixture
def api(client, monkeypatch):
    """get_reservation talks to the app in-process instead of over the network."""
    monkeypatch.setattr(api_client, "_http", client)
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


def test_api_down_is_retried_then_reported(monkeypatch):
    """Tool contract 2.0 (chapter 5): a dropped connection is retried by ToolRetryMiddleware instead
    of going straight back to the model as data. When the retries run out, the model is told."""
    import httpx
    monkeypatch.setattr(api_client, "_http", httpx.Client(base_url="http://127.0.0.1:9"))  # nothing listens here
    with pytest.raises(api_client.TransientAPIError, match="api_unreachable"):
        tools.get_reservation.invoke({"pnr": "PDLFAM"})
    model = scripted(call("get_reservation", pnr="PDLFAM"), answer("The booking system isn't answering."))
    state = ask(build_agent(model, retry_delay=0.0), "PNR PDLFAM")
    [observed] = tool_messages(state)
    assert observed.status == "error" and "api_unreachable" in observed.content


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


def test_step5_structured_response(api):
    from langchain.agents.structured_output import ProviderStrategy
    s5 = step("step5_structured_response")
    model = scripted(call("get_reservation", pnr="PSHAH2"),
                     answer('{"pnr": "PSHAH2", "passengers": 1, "disrupted": true, "next_step": "needs_rebooking"}'))
    result = s5.main(build_agent(model, response_format=ProviderStrategy(s5.ReservationStatus)), "PSHAH2")
    assert result == s5.ReservationStatus(pnr="PSHAH2", passengers=1, disrupted=True, next_step="needs_rebooking")


def _bedrock_model(client):
    """The real ChatBedrockConverse for Sonnet 5.5, with only the network call replaced."""
    from langchain_aws import ChatBedrockConverse
    model = ChatBedrockConverse(model="global.anthropic.claude-sonnet-5-5", region_name="us-east-1", max_tokens=4096)
    model.client = client
    return model


def test_toolstrategy_fails_on_sonnet_5_5_before_any_request():
    """Found running step 5 against Bedrock: ToolStrategy forces a tool call (tool_choice "any"), and
    langchain-aws knows Sonnet 5.5 rejects forced tool use. A scripted model never shows this."""
    from langchain.agents.structured_output import ToolStrategy
    s5 = step("step5_structured_response")
    bedrock = FakeBedrock([])
    agent = build_agent(_bedrock_model(bedrock), response_format=ToolStrategy(s5.ReservationStatus))
    with pytest.raises(ValueError, match="does not currently support tool_choice of type any"):
        agent.invoke({"messages": [{"role": "user", "content": "Check reservation PSHAH2."}]})
    assert bedrock.requests == []  # it fails in our process, before Bedrock is called


def test_providerstrategy_sends_bedrock_a_json_schema_and_no_forced_tool(api):
    from langchain.agents.structured_output import ProviderStrategy
    s5 = step("step5_structured_response")
    usage = {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
    bedrock = FakeBedrock([  # real replies always carry usage and metrics; the adapter reads them
        {**converse_tool("PSHAH2"), **usage},
        {**converse_text('{"pnr": "PSHAH2", "passengers": 1, "disrupted": true, "next_step": "needs_rebooking"}'), **usage},
    ])
    result = s5.main(build_agent(_bedrock_model(bedrock), response_format=ProviderStrategy(s5.ReservationStatus)), "PSHAH2")
    assert result.next_step == "needs_rebooking"
    for request in bedrock.requests:
        assert "toolChoice" not in request.get("toolConfig", {})
        schema = json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
        assert schema["additionalProperties"] is False  # Bedrock requires it; langchain-aws adds it


# ---------- settings ----------

def test_default_model_is_sonnet_5_5_through_an_inference_profile(monkeypatch):
    monkeypatch.delenv("WIREDPANDA_MODEL_ID", raising=False)
    assert config.model_id() == "global.anthropic.claude-sonnet-5-5"


def test_make_model_builds_without_calling_aws(monkeypatch):
    from agent.model import make_model
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    model = make_model()
    assert model.model_id == config.model_id() and model.max_tokens == 4096


# ---------- step 4: other ways a run ends ----------

def test_step4_return_direct_ends_the_run_with_the_tools_output(api):
    s4 = step("step4_controls")
    model = scripted(call("get_flight_status", flight_id="WPD1132-2027-01-15"), answer("never reached"))
    out = s4.main(s4.build_controlled_agent(model), "Status of WPD1132-2027-01-15?")
    assert out == "WPD 1132 DEN-MCO, 2027-01-15T17:43:00Z: cancelled"
    assert len(model.seen) == 1  # the model wasn't called again


def test_step4_tool_call_limit_blocks_extra_calls_and_model_limit_ends_the_run(api):
    s4 = step("step4_controls")
    model = scripted(*[call("get_reservation", call_id=f"c{i}", pnr="PDLFAM") for i in range(6)], answer("done"))
    state = s4.build_controlled_agent(model).invoke({"messages": [{"role": "user", "content": "PDLFAM"}]})
    results = tool_messages(state)
    assert [m.status for m in results] == ["success", "success", "success", "error"]
    assert "Tool call limit exceeded" in results[-1].content  # the 4th lookup was blocked, not run
    assert len(model.seen) == 4 and "Model call limits exceeded" in state["messages"][-1].content


def test_middleware_adds_graph_steps_so_recursion_limit_stops_being_a_turn_limit(api):
    """Measured: with two limit middleware, 2 x turns of recursion limit allows far fewer turns."""
    s4 = step("step4_controls")
    model = scripted(*[call("get_reservation", call_id=f"c{i}", pnr="PDLFAM") for i in range(6)], answer("done"))
    with pytest.raises(GraphRecursionError):
        ask(s4.build_controlled_agent(model), "PDLFAM", max_turns=5)
    assert len(model.seen) < 5


# ---------- ToolRetryMiddleware: what it retries, measured (book issue 22) ----------

def test_tool_retry_middleware_defaults_in_the_pinned_langchain():
    """The chapter may state these defaults: they come from the installed package, not a web page."""
    import inspect

    from langchain.agents.middleware import ToolRetryMiddleware

    params = inspect.signature(ToolRetryMiddleware.__init__).parameters
    defaults = {k: params[k].default for k in ("max_retries", "backoff_factor", "initial_delay", "max_delay",
                                               "jitter", "on_failure")}
    assert defaults == {"max_retries": 2, "backoff_factor": 2.0, "initial_delay": 1.0, "max_delay": 60.0,
                        "jitter": True, "on_failure": "continue"}


def _retry_agent(model, tool):
    from langchain.agents import create_agent
    from langchain.agents.middleware import ToolRetryMiddleware

    # initial_delay=0 so the test doesn't sleep; the retry count and order are what's measured
    return create_agent(model, tools=[tool], middleware=[ToolRetryMiddleware(initial_delay=0, jitter=False)])


def test_tool_retry_middleware_retries_a_tool_that_raises():
    from langchain_core.tools import tool

    attempts = []

    @tool
    def flaky_lookup(pnr: str) -> str:
        """Look up a booking; fails twice, then works."""
        attempts.append(pnr)
        if len(attempts) < 3:
            raise ConnectionError("API unreachable")
        return "confirmed"

    model = scripted(call("flaky_lookup", pnr="PDLFAM"), answer("It's confirmed."))
    state = _retry_agent(model, flaky_lookup).invoke({"messages": [{"role": "user", "content": "PDLFAM"}]})
    [observed] = tool_messages(state)
    assert len(attempts) == 3  # the first try plus max_retries=2 retries
    assert observed.status == "success" and observed.content == "confirmed"


def test_tool_retry_middleware_does_not_retry_an_error_the_tool_returns():
    """get_reservation returns API errors (429, 503) as data instead of raising, so nothing retries them."""
    from langchain_core.tools import tool

    attempts = []

    @tool
    def returns_429(pnr: str) -> dict:
        """Look up a booking; the API says it's rate limited."""
        attempts.append(pnr)
        return {"error": {"code": "rate_limited", "message": "slow down", "retryable": True}}

    model = scripted(call("returns_429", pnr="PDLFAM"), answer("Please try again shortly."))
    state = _retry_agent(model, returns_429).invoke({"messages": [{"role": "user", "content": "PDLFAM"}]})
    [observed] = tool_messages(state)
    assert len(attempts) == 1 and observed.status == "success" and "rate_limited" in observed.content
