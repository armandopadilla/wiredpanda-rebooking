"""The WiredPanda MCP server (chapter 7): the agent's eight tools, served to any MCP client.

Chapter 5's tools lived inside the agent, so every check they made (whose booking it is, one
idempotency key per action, the approval rules) held only for our agent. Here the same tools run
in a server, and the checks the server can see move with them (bible D43):
- Own booking: every booking is checked against the caller from the token (identity.py).
- Idempotency: the key is built from the token's conversation ID; a write without one is refused.
- Consent, split: a write that needs the passenger's words is refused without a quote. Whether
  the words really are in the conversation only the agent can check, so it does (agent/mcp_client.py).
- Approval rules and retries: as before, but here, so every client gets them.

The tools' names, descriptions and argument schemas are the agent's own (agent/tools.py), so the
model sees the same contract whether a tool runs in the agent or behind MCP.
Run: python -m mcp_server   (Streamable HTTP on http://127.0.0.1:8100/mcp)
"""


import time
from typing import Annotated

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from agent import api_client, tools as agent_tools
from agent.api_client import TransientAPIError
from agent.approval_rules import RULES, Needs
from agent.context import slim_flights
from mcp_server import identity

# Hints for clients (MCP tool annotations). In Python they're snake_case; on the wire, readOnlyHint etc.
# Writes are idempotent: the same call twice in one conversation does the action once.
READ = ToolAnnotations(read_only_hint=True)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True)
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True)  # changes what's there

RETRY_DELAYS = (1.0, 2.0)  # chapter 5's retry, now in the server: two retries, about 1 s then 2 s


def _field(model, name):
    return Annotated[model.model_fields[name].annotation, model.model_fields[name]]


def _retrying(call, delays=None):
    """Retry what may pass (429, 503, the API unreachable). A write is safe to retry because its
    idempotency key names the action, not the attempt. When retries run out, the error is data."""
    for delay in (*(RETRY_DELAYS if delays is None else delays), None):
        try:
            return call()
        except TransientAPIError as e:
            if delay is None:
                return {"error": e.error}
            time.sleep(delay)


def _who():
    """The caller and conversation, or why we can't tell, as data. The lookup asks the API (the
    passenger's bookings), so it gets the same retries as a tool's own calls, and a failure comes
    back as an error the model can read, like every other WiredPanda error."""
    try:
        found = _retrying(identity.current_caller)
    except PermissionError as e:   # the token names no one the airline knows
        return None, None, {"code": "caller_unknown", "message": str(e), "retryable": False}
    except RuntimeError as e:      # the API answered the lookup with an error
        return None, None, {"code": "caller_lookup_failed", "message": str(e), "retryable": False}
    if isinstance(found, dict):    # retries ran out: {"error": {...}}
        return None, None, found["error"]
    caller, conversation = found
    return caller, conversation, None


def _write(name: str, path: str, body: dict, passenger_request: str | None = None, pnr: str | None = None) -> dict:
    caller, conversation, error = _who()
    if error:
        return agent_tools.WriteResult(status="error", error=error, message=f"Not done: {error['message']}").model_dump()
    if not conversation:
        return agent_tools.WriteResult(
            status="error", message="Not done: this chat has no conversation ID, so a retry could repeat the write.",
            error={"code": "no_conversation", "message": "The token names no conversation.", "retryable": False},
        ).model_dump()
    consent = None
    if RULES[name] is Needs.PASSENGER_WORDS and not (passenger_request or "").strip():
        consent = "no words from the passenger were quoted"
    return _retrying(lambda: agent_tools.write_action(name, path, body, caller, conversation, consent, pnr))


def build_server(verifier=None, name: str = "wiredpanda") -> FastMCP:
    mcp = FastMCP(name, auth=verifier or identity.verifier(),
                  instructions="WiredPanda Airline's rebooking tools. Every call acts for the signed-in caller.")
    T = agent_tools

    # ------------------------------------------------------------ read tools

    @mcp.tool(description=T.get_reservation.description, annotations=READ)
    def get_reservation(pnr: _field(T.ReservationInput, "pnr")) -> dict:
        caller, _, error = _who()
        if error or (error := T.booking_problem(caller, pnr)):
            return {"error": error}
        return _retrying(lambda: api_client.get(f"/reservations/{pnr.upper()}"))

    @mcp.tool(description=T.get_disruption.description, annotations=READ)
    def get_disruption(flight_id: _field(T.DisruptionInput, "flight_id")) -> dict:
        if error := _who()[2]:
            return {"error": error}
        return _retrying(lambda: api_client.get(f"/disruptions/{flight_id}"))

    @mcp.tool(description=T.search_flights.description, annotations=READ)
    def search_flights(origin: _field(T.SearchInput, "origin"), destination: _field(T.SearchInput, "destination"),
                       after: _field(T.SearchInput, "after") = None,
                       min_seats: _field(T.SearchInput, "min_seats") = 1) -> dict:
        if error := _who()[2]:
            return {"error": error}
        return slim_flights(_retrying(lambda: api_client.get(
            "/flights/search", origin=origin.upper(), destination=destination.upper(), after=after,
            min_seats=min_seats)))

    # ------------------------------------------------------------ write tools


    @mcp.tool(description=T.rebook_passenger.description, annotations=DESTRUCTIVE)
    def rebook_passenger(pnr: _field(T.RebookInput, "pnr"), from_flight_id: _field(T.RebookInput, "from_flight_id"),
                         to_flight_id: _field(T.RebookInput, "to_flight_id"),
                         passenger_request: _field(T.RebookInput, "passenger_request")) -> dict:
        return _write("rebook_passenger", f"/reservations/{pnr.upper()}/rebook",
                      {"from_flight_id": from_flight_id, "to_flight_id": to_flight_id}, passenger_request, pnr)

    @mcp.tool(description=T.issue_refund.description, annotations=DESTRUCTIVE)
    def issue_refund(pnr: _field(T.RefundInput, "pnr"), reason: _field(T.RefundInput, "reason"),
                     passenger_request: _field(T.RefundInput, "passenger_request")) -> dict:
        return _write("issue_refund", f"/reservations/{pnr.upper()}/refunds", {"reason": reason},
                      passenger_request, pnr)

    @mcp.tool(description=T.issue_compensation.description, annotations=WRITE)
    def issue_compensation(pnr: _field(T.CompensationInput, "pnr"),
                           passenger_id: _field(T.CompensationInput, "passenger_id"),
                           kind: _field(T.CompensationInput, "kind"), amount: _field(T.CompensationInput, "amount"),
                           passenger_request: _field(T.CompensationInput, "passenger_request")) -> dict:
        return _write("issue_compensation", f"/reservations/{pnr.upper()}/compensation",
                      {"passenger_id": passenger_id, "kind": kind, "amount": amount}, passenger_request, pnr)

    @mcp.tool(description=T.issue_care_voucher.description, annotations=WRITE)
    def issue_care_voucher(pnr: _field(T.CareVoucherInput, "pnr"),
                           passenger_id: _field(T.CareVoucherInput, "passenger_id"),
                           kind: _field(T.CareVoucherInput, "kind"), amount: _field(T.CareVoucherInput, "amount")) -> dict:
        return _write("issue_care_voucher", f"/reservations/{pnr.upper()}/care-vouchers",
                      {"passenger_id": passenger_id, "kind": kind, "amount": amount}, pnr=pnr)

    @mcp.tool(description=T.request_approval.description, annotations=WRITE)
    def request_approval(action_type: _field(T.ApprovalInput, "action_type"),
                         payload: _field(T.ApprovalInput, "payload"),
                         reason: _field(T.ApprovalInput, "reason")) -> dict:
        return _write("request_approval", "/approvals",
                      {"action_type": action_type, "payload": {**payload, "reason": reason}}, pnr=payload.get("pnr"))

    return mcp
