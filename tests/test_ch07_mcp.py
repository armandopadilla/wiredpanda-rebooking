"""Chapter 7: the WiredPanda MCP server, its identity check, and the agent's side of the split checks.

The server runs for real over Streamable HTTP in a thread, with its own signing key, and talks to
the test API. No model is called."""

import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastmcp import Client
from fastmcp.server.auth.providers.jwt import RSAKeyPair
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import api_client
from agent.mcp_client import ConsentCheck, load_tools
from agent.tool_contracts import saved
from mcp_server import identity, server as mcp_server

KEYS = RSAKeyPair.generate()
OTHER_KEYS = RSAKeyPair.generate()


@pytest.fixture
def api(client, monkeypatch):
    monkeypatch.setattr(api_client, "_http", client)
    return client


@pytest.fixture(scope="module")
def url():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    app = mcp_server.build_server(verifier=identity.verifier(KEYS)).http_app()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True


def passenger_of(api, pnr: str) -> str:
    return api.get(f"/reservations/{pnr}").json()["passengers"][0]["passenger_id"]


def token(passenger_id=None, conversation="conv-test", role="passenger", keys=KEYS, **kw):
    return identity.issue_token(conversation, passenger_id=passenger_id, role=role, keys=keys, **kw)


def call(url, auth, tool, args):
    async def go():
        async with Client(url, auth=auth) as c:
            r = await c.call_tool(tool, args, raise_on_error=False)
            return r.is_error, (r.data if not r.is_error else r.content[0].text)
    return asyncio.run(go())


# ---------------------------------------------------------------- the contract and the identity check


def test_server_tools_keep_the_agents_contract():
    # Names, descriptions and argument schemas match agent/tool_contracts.json, so the model sees
    # the same tools whether they run in the agent or behind MCP.
    tools = {t.name: t for t in asyncio.run(mcp_server.build_server(identity.verifier(KEYS)).list_tools())}
    contract = saved()["tools"]
    assert sorted(tools) == sorted(contract)
    for name, t in tools.items():
        want = contract[name]
        assert t.description == want["description"]
        assert set(t.parameters["properties"]) == set(want["parameters"]["properties"])
        assert set(t.parameters.get("required", [])) == set(want["parameters"].get("required", []))
        for arg, spec in want["parameters"]["properties"].items():
            assert t.parameters["properties"][arg].get("description") == spec.get("description")
    assert tools["get_reservation"].annotations.read_only_hint is True
    assert tools["issue_refund"].annotations.destructive_hint is True


def test_signed_in_passenger_reads_own_booking_only(api, url):
    me = token(passenger_of(api, "PSHAH2"))
    is_error, answer = call(url, me, "get_reservation", {"pnr": "PSHAH2"})
    assert not is_error and answer["pnr"] == "PSHAH2"
    is_error, answer = call(url, me, "get_reservation", {"pnr": "PDLFAM"})
    assert not is_error and answer["error"]["code"] == "not_your_booking"


def test_the_model_cannot_name_the_passenger(api, url):
    # No tool takes a passenger_id for the caller: an extra argument is refused by the schema.
    is_error, message = call(url, token(passenger_of(api, "PSHAH2")), "get_reservation",
                             {"pnr": "PDLFAM", "passenger_id": passenger_of(api, "PDLFAM")})
    assert is_error and "validation error" in message


@pytest.mark.parametrize("bad", ["none", "other_key", "other_audience", "expired"])
def test_requests_without_a_good_token_are_refused(api, url, bad):
    pid = passenger_of(api, "PSHAH2")
    auth = {"none": None,
            "other_key": token(pid, keys=OTHER_KEYS),
            "other_audience": KEYS.create_token(subject=pid, issuer=identity.ISSUER, audience="someone-else",
                                                additional_claims={"role": "passenger", "sid": "c"}),
            "expired": token(pid, minutes=-1)}[bad]
    with pytest.raises(Exception, match="401|Unauthorized|error response"):
        call(url, auth, "get_reservation", {"pnr": "PSHAH2"})


def test_gate_agent_is_not_limited_to_one_passenger(api, url):
    desk = token(role="gate_agent", staff_id="desk-7")
    for pnr in ("PSHAH2", "PDLFAM"):
        is_error, answer = call(url, desk, "get_reservation", {"pnr": pnr})
        assert not is_error and answer["pnr"] == pnr


def test_stdio_has_no_caller():
    # Outside an HTTP request there is no token, so there is no one to act for.
    with pytest.raises(PermissionError, match="no signed-in caller"):
        identity.current_caller()


# ---------------------------------------------------------------- writes: the checks the server can see


def rebook_args(api, pnr="PDLFAM", passenger_request="please get us on the next flight"):
    res = api.get(f"/reservations/{pnr}").json()
    seg = next(s for s in res["segments"] if s["segment_status"] == "cancelled")
    flights = api.get("/flights/search", params={"origin": seg["origin"], "destination": seg["destination"],
                                                  "after": seg["scheduled_departure"],
                                                  "min_seats": len(res["passengers"])}).json()["flights"]
    to = next(f for f in flights if f["carrier"] == "WPD")
    return {"pnr": pnr, "from_flight_id": seg["flight_id"], "to_flight_id": to["flight_id"],
            "passenger_request": passenger_request}


def test_write_without_the_passengers_words_is_refused(api, url):
    me = token(passenger_of(api, "PDLFAM"))
    _, answer = call(url, me, "rebook_passenger", rebook_args(api, passenger_request="  "))
    assert answer["status"] == "needs_confirmation"


def test_write_without_a_conversation_is_refused(api, url):
    _, answer = call(url, token(passenger_of(api, "PDLFAM"), conversation=""), "rebook_passenger", rebook_args(api))
    assert answer["status"] == "error" and answer["error"]["code"] == "no_conversation"


def test_same_write_twice_in_one_conversation_happens_once(api, url):
    me, args = token(passenger_of(api, "PDLFAM"), conversation="conv-twice"), rebook_args(api)
    first = call(url, me, "rebook_passenger", args)[1]
    second = call(url, me, "rebook_passenger", args)[1]
    assert first["status"] == second["status"] == "done"
    assert first["result"] == second["result"]  # the API answered the second from its idempotency record
    segments = api.get("/admin/state/PDLFAM").json()["segments"]
    assert sum(s["flight_id"] == args["to_flight_id"] for s in segments) == 1


def test_another_passengers_booking_cannot_be_written(api, url):
    _, answer = call(url, token(passenger_of(api, "PSHAH2")), "rebook_passenger", rebook_args(api))
    assert answer["status"] == "error" and answer["error"]["code"] == "not_your_booking"


def test_server_retries_what_may_pass_and_returns_the_rest_as_data():
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 2:
            raise api_client.TransientAPIError({"code": "rate_limited", "message": "slow down", "retryable": True})
        return {"ok": True}

    assert mcp_server._retrying(flaky, delays=(0, 0)) == {"ok": True} and len(attempts) == 2

    def down():
        raise api_client.TransientAPIError({"code": "api_unreachable", "message": "down", "retryable": True})

    assert mcp_server._retrying(down, delays=(0,)) == {"error": {"code": "api_unreachable", "message": "down",
                                                                 "retryable": True}}


# ---------------------------------------------------------------- the agent's half: the consent check


class _Request:
    def __init__(self, quote, said):
        self.tool_call = {"name": "rebook_passenger", "id": "call-1",
                          "args": {"pnr": "PDLFAM", "passenger_request": quote}}
        self.state = {"messages": [HumanMessage(said), AIMessage("checking")]}


def test_agent_checks_the_quote_before_the_call_leaves():
    sent = []
    handler = lambda request: sent.append(request) or ToolMessage("{}", tool_call_id="call-1")  # noqa: E731
    stopped = ConsentCheck().wrap_tool_call(_Request("refund me", "please rebook us"), handler)
    assert json.loads(stopped.content)["status"] == "needs_confirmation" and sent == []
    ConsentCheck().wrap_tool_call(_Request("please rebook us", "please rebook us"), handler)
    assert len(sent) == 1


def test_agent_gets_the_tools_with_the_token_on_the_connection(api, url):
    tools = asyncio.run(load_tools(token(passenger_of(api, "PSHAH2")), url))
    by_name = {t.name: t for t in tools}
    assert len(tools) == 8 and "passenger_id" not in by_name["get_reservation"].args
    answer = asyncio.run(by_name["get_reservation"].ainvoke({"pnr": "PSHAH2"}))
    assert "PSHAH2" in json.dumps(answer)


def test_blocked_writes_counts_mcp_results():
    from evals.hub_shutdown import blocked_writes
    block = [{"type": "text", "text": json.dumps({"status": "needs_approval", "message": "x"})}]
    assert blocked_writes([ToolMessage(content=block, tool_call_id="1")]) == 1


# ---------------------------------------------------------------- the chapter's examples


def test_step2_calls_the_hello_server_over_stdio():
    from examples.ch07_mcp import step2_call_it
    out = asyncio.run(step2_call_it.main())
    assert out == {"tools": ["get_flight_status"], "answer": "delayed 40 minutes, gate B3"}


def test_step3_shows_stdio_has_no_caller_and_http_checks_the_token(api, monkeypatch):
    from examples.ch07_mcp import step3_who_is_calling as step3
    monkeypatch.setattr(identity, "_keys", KEYS)  # sign with the test key, never write var/
    assert asyncio.run(step3.over_stdio()).startswith("nobody")
    assert step3.main() == {"PSHAH2": "answered", "PDLFAM": "not_your_booking", "no token": "refused (MCPError)"}


def test_step4_runs_the_agent_through_the_server(api, url, monkeypatch):
    from examples.ch07_mcp import step4_wiredpanda_over_mcp as step4
    from fakes import ScriptedModel, answer, call as ask_tool
    monkeypatch.setattr(identity, "_keys", KEYS)
    model = ScriptedModel(responses=[ask_tool("get_reservation", pnr="PSHAH2"),
                                     ask_tool("get_reservation", call_id="call_2", pnr="PDLFAM"),
                                     answer("Here is what I found.")])
    state = asyncio.run(step4.main(model=model, url=url))
    results = [m for m in state["messages"] if m.type == "tool"]
    assert "PSHAH2" in json.dumps(results[0].content)
    assert "not_your_booking" in json.dumps(results[1].content)  # the server, not the prompt, refused it


def test_eval_stops_before_any_case_when_the_server_is_down_or_refuses_us(url, monkeypatch, capsys):
    from evals import run
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    nothing_there = f"http://127.0.0.1:{s.getsockname()[1]}/mcp"
    s.close()
    assert "isn't reachable" in run.mcp_problem(nothing_there)
    monkeypatch.setattr(identity, "_keys", OTHER_KEYS)  # this run signs with a key the server doesn't know
    assert "refused our token" in run.mcp_problem(url)
    monkeypatch.setattr(identity, "_keys", KEYS)
    assert run.mcp_problem(url) is None
    monkeypatch.setattr(run, "mcp_problem", lambda url=None: "The MCP server isn't reachable at x.")
    assert run.main(["--mcp", "--limit", "1"], api="unused") == 2
    assert "isn't reachable" in capsys.readouterr().err


def test_an_api_without_the_bookings_endpoint_is_not_blamed_on_the_passenger(monkeypatch):
    # Seen on the first live run: an API started before chapter 7 answered 404 Not Found, and the
    # server told the agent the passenger was unknown.
    from fastmcp.server.auth.auth import AccessToken
    monkeypatch.setattr(identity, "get_access_token", lambda: AccessToken(
        token="t", client_id="P000006", scopes=[], claims={"sub": "P000006", "role": "passenger", "sid": "c"}))
    monkeypatch.setattr(api_client, "get", lambda path, **kw: {"error": {"code": "http_error", "message": "Not Found"}})
    with pytest.raises(RuntimeError, match="http_error: Not Found"):
        identity.current_caller()
    monkeypatch.setattr(api_client, "get", lambda path, **kw: {"error": {"code": "passenger_not_found", "message": "x"}})
    with pytest.raises(PermissionError, match="isn't known"):
        identity.current_caller()


def test_client_and_server_agree_on_the_2026_07_28_protocol(api, url):
    async def go():
        async with Client(url, auth=token(passenger_of(api, "PSHAH2"))) as c:
            return c.protocol_version
    assert asyncio.run(go()) == "2026-07-28"


def test_annotations_reach_the_client_in_the_specs_camelcase(api, url):
    # In Python the SDK names them read_only_hint and so on; what a client receives is camelCase.
    async def go():
        async with Client(url, auth=token(passenger_of(api, "PSHAH2"))) as c:
            return {t.name: t.model_dump(by_alias=True, exclude_none=True)["annotations"] for t in await c.list_tools()}
    hints = asyncio.run(go())
    assert hints["get_reservation"] == {"readOnlyHint": True}
    assert hints["issue_refund"] == {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True}
    assert hints["rebook_passenger"] == hints["issue_refund"]  # a rebooking replaces the flight: destructive too
    assert hints["issue_compensation"]["destructiveHint"] is False  # vouchers only add


def test_step1_hello_server_answers_from_its_board():
    from examples.ch07_mcp import step1_hello_server as step1
    tool = asyncio.run(step1.mcp.list_tools())[0]
    assert tool.name == "get_flight_status"
    assert asyncio.run(step1.mcp.call_tool("get_flight_status", {"flight": "wpd 303"})).structured_content == {"result": "cancelled"}


def test_a_failed_caller_lookup_is_retried_then_comes_back_as_data(api, url, monkeypatch):
    # Draft 7 review: the lookup of who is calling ran outside the retries, so a 429 or 503 there
    # escaped as an exception instead of the error data the model reads everywhere else.
    monkeypatch.setattr(mcp_server, "RETRY_DELAYS", (0, 0))
    real, attempts = identity.current_caller, []

    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise api_client.TransientAPIError({"code": "rate_limited", "message": "slow down", "retryable": True})
        return real()

    monkeypatch.setattr(identity, "current_caller", flaky)
    me = token(passenger_of(api, "PSHAH2"))
    is_error, answer = call(url, me, "get_reservation", {"pnr": "PSHAH2"})
    assert not is_error and answer["pnr"] == "PSHAH2" and len(attempts) == 2  # retried, then answered

    def down():
        raise api_client.TransientAPIError({"code": "api_unreachable", "message": "down", "retryable": True})

    monkeypatch.setattr(identity, "current_caller", down)
    is_error, answer = call(url, me, "get_disruption", {"flight_id": "WPD1042-2027-01-15"})
    assert not is_error and answer["error"]["code"] == "api_unreachable"  # data, not an exception

    def lookup_broken():
        raise RuntimeError("couldn't look up the signed-in passenger's bookings: http_error: Not Found")

    monkeypatch.setattr(identity, "current_caller", lookup_broken)
    is_error, answer = call(url, me, "rebook_passenger", rebook_args(api))
    assert not is_error and answer["status"] == "error" and answer["error"]["code"] == "caller_lookup_failed"


def test_python_m_mcp_server_serves_http_on_the_configured_port(monkeypatch):
    # mcp_server/__main__.py: what `python -m mcp_server` runs.
    import mcp_server.__main__ as entry
    ran = {}

    class Fake:
        def run(self, **kw):
            ran.update(kw)

    monkeypatch.setattr(entry, "build_server", lambda: Fake())
    monkeypatch.setenv("WIREDPANDA_MCP_PORT", "8123")
    entry.main()
    assert ran == {"transport": "http", "host": "127.0.0.1", "port": 8123}
