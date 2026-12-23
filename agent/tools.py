"""Tools the agent can ask the harness to run.

Chapter 3 had one read tool. Chapter 5 adds what a rebooking needs: two more read tools (get_ and
search_ names) and five write tools (every other name). Eight in all: the rulebook goes in the
system prompt instead of a ninth tool the agent would call on every request. The API does the work and
enforces the airline's rules; these tools describe each action to the model, check the approval
rules (approval_rules.py) and send each write once (api_client.py).

TOOL_CONTRACT_VERSION changes whenever a tool's name, description or schema changes, and
tool_contracts.json records what each version looks like (tests/test_ch05_tools.py checks it).
"""

from __future__ import annotations

from typing import Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent import api_client
from agent.api_client import Caller, http  # noqa: F401  (chapter 3's step 4 imports http from here)
from agent.approval_rules import NEEDS_APPROVAL, RULES, Needs, consent_problem
from agent.context import slim_flights

TOOL_CONTRACT_VERSION = "2.2"  # 1.0: chapter 3's get_reservation, which returned connection errors as data.
# 2.1: passenger_request may quote a gate agent's words too.
# 2.2: search_flights says how partner flights are marked (their carrier), not a partner field that never existed

PNR = Field(description="The 6-character record locator, e.g. PDLFAM", pattern=r"^[A-Za-z0-9]{6}$")
FLIGHT_ID = Field(description="A flight ID as the API writes it, e.g. WPD1132-2027-01-15")
PASSENGER_REQUEST = Field(description="The requester's own words from their latest message that ask for this "
                                      "(the passenger's, or a gate agent's), quoted exactly, e.g. 'please get me "
                                      "on the next flight'. If they didn't ask for it, don't call this tool: "
                                      "describe it and ask them first.")


# ---------------------------------------------------------------- output shape for writes

class WriteResult(BaseModel):
    """Every write tool answers in this shape, so the model always knows what happened."""
    status: Literal["done", "needs_confirmation", "needs_approval", "error"]
    message: str = Field(description="What happened, in one plain sentence")
    result: dict | None = Field(default=None, description="The API's answer when status is done")
    error: dict | None = Field(default=None, description="The API's error (code, message, retryable)")


def _caller(runtime: ToolRuntime) -> Caller:
    return runtime.context if isinstance(runtime.context, Caller) else Caller()


def _conversation(runtime: ToolRuntime) -> str:
    """Stable for the whole conversation, so the same action asked for twice gets the same
    idempotency key. The caller's conversation ID if it gave one (chapter 6: compaction replaces the
    first message with a summary, so its ID can change mid-conversation); otherwise the ID of the
    first message (LangGraph gives every message an ID)."""
    caller = getattr(runtime, "context", None)
    if getattr(caller, "conversation_id", None):
        return caller.conversation_id
    messages = (runtime.state or {}).get("messages") or []
    first = messages[0] if messages else None
    return str(getattr(first, "id", None) or (runtime.config or {}).get("configurable", {}).get("thread_id")
               or "no-conversation")


def booking_problem(caller: Caller, pnr: str | None) -> dict | None:
    """When a passenger is signed in, the agent may touch only their bookings (bible D38).

    The API checks this itself only for callers with the passenger role, and the agent writes as
    `agent`, so the check lives here, in code, not in the prompt. Gate agents and runs with nobody
    signed in aren't limited by it."""
    if not caller.passenger_id or not pnr or pnr.upper() in {b.upper() for b in caller.bookings}:
        return None
    return {"code": "not_your_booking", "retryable": False,
            "message": f"Booking {pnr.upper()} isn't one of the signed-in passenger's bookings."}


def write_action(name: str, path: str, body: dict, caller: Caller, conversation: str,
                 consent: str | None = None, pnr: str | None = None) -> dict:
    """Send one write and describe what happened as a WriteResult. Shared by the agent's own tools
    and chapter 7's MCP server, which knows the caller from its token instead of the run's context.

    `consent` is why the passenger's words don't count (None when they do, or when the action
    doesn't need them); the caller of this function decides how to check."""
    if error := booking_problem(caller, pnr):
        return WriteResult(status="error", error=error, message=f"Not done: {error['message']}").model_dump()
    if consent:
        return WriteResult(status="needs_confirmation",
                           message=f"Not done: {consent}. Describe this action to the passenger and ask them "
                                   "to confirm; call again with their reply as passenger_request.").model_dump()
    key = api_client.idempotency_key(conversation, name, {"path": path, **body})
    answer = api_client.write(path, body, caller, key)
    error = answer.get("error") if isinstance(answer, dict) else None
    if error and error.get("code") in NEEDS_APPROVAL:
        return WriteResult(status="needs_approval", error=error,
                           message="Not done: this is above what the agent may do on its own. Either decline, or "
                                   "call request_approval and tell the passenger a person will decide.").model_dump()
    if error:
        return WriteResult(status="error", error=error, message=f"Not done: {error['message']}").model_dump()
    return WriteResult(status="done", result=answer, message="Done.").model_dump()


def _write(name: str, path: str, body: dict, runtime: ToolRuntime, passenger_request: str | None = None,
           pnr: str | None = None) -> dict:
    consent = None
    if RULES[name] is Needs.PASSENGER_WORDS:  # the agent has the conversation, so it checks the quote itself
        consent = consent_problem(passenger_request or "", (runtime.state or {}).get("messages") or [])
    return write_action(name, path, body, _caller(runtime), _conversation(runtime), consent, pnr)


# ---------------------------------------------------------------- read tools

class ReservationInput(BaseModel):
    pnr: str = PNR


@tool(args_schema=ReservationInput)
def get_reservation(pnr: str, runtime: ToolRuntime = None) -> dict:
    """Look up one WiredPanda reservation by its record locator (PNR).

    Returns the booking, its passengers (with their passenger IDs) and its flight segments with
    their current status. If the lookup fails, returns {"error": {"code", "message", "retryable"}}.
    """
    if runtime is not None and (error := booking_problem(_caller(runtime), pnr)):
        return {"error": error}
    return api_client.get(f"/reservations/{pnr.upper()}")


class DisruptionInput(BaseModel):
    flight_id: str = FLIGHT_ID


@tool(args_schema=DisruptionInput)
def get_disruption(flight_id: str) -> dict:
    """Find out why a flight was cancelled or delayed: its cause, whether WiredPanda caused it
    (controllable) and the delay. Call it before deciding what a passenger is owed: weather means no
    meals, hotel or compensation; an airline-caused disruption means care may be owed."""
    return api_client.get(f"/disruptions/{flight_id}")


class SearchInput(BaseModel):
    origin: str = Field(description="3-letter airport code, e.g. DEN", min_length=3, max_length=3)
    destination: str = Field(description="3-letter airport code, e.g. MCO", min_length=3, max_length=3)
    after: str | None = Field(default=None, description="Earliest departure, ISO 8601 UTC, e.g. 2027-01-15T20:00:00Z")
    min_seats: int = Field(default=1, ge=1, le=9, description="Seats needed: the whole party travels together")


@tool(args_schema=SearchInput)
def search_flights(origin: str, destination: str, after: str | None = None, min_seats: int = 1) -> dict:
    """Search flights between two airports, soonest first, with at least `min_seats` free seats.

    Includes partner-airline flights: their carrier isn't WPD. Use WiredPanda flights first; offer a
    partner seat only if WiredPanda has no seat within 24 hours.
    """
    return slim_flights(api_client.get("/flights/search", origin=origin.upper(), destination=destination.upper(),
                                       after=after, min_seats=min_seats))


# ---------------------------------------------------------------- write tools

class RebookInput(BaseModel):
    pnr: str = PNR
    from_flight_id: str = Field(description="The cancelled flight the booking is on now")
    to_flight_id: str = Field(description="The flight to move the whole booking to (same route)")
    passenger_request: str = PASSENGER_REQUEST


@tool(args_schema=RebookInput)
def rebook_passenger(pnr: str, from_flight_id: str, to_flight_id: str, passenger_request: str,
                     runtime: ToolRuntime) -> dict:
    """Move a whole booking from its cancelled flight to another flight on the same route.

    A write: it changes the booking. Everyone on the booking moves together. Returns a WriteResult.
    """
    return _write("rebook_passenger", f"/reservations/{pnr.upper()}/rebook",
                  {"from_flight_id": from_flight_id, "to_flight_id": to_flight_id}, runtime, passenger_request, pnr)


class RefundInput(BaseModel):
    pnr: str = PNR
    reason: str = Field(description="Why, in a few words, e.g. 'flight cancelled, passenger declined rebooking'",
                        max_length=500)
    passenger_request: str = PASSENGER_REQUEST


@tool(args_schema=RefundInput)
def issue_refund(pnr: str, reason: str, passenger_request: str, runtime: ToolRuntime) -> dict:
    """Refund the whole fare of a cancelled booking whose passenger doesn't want to be rebooked.

    A write: the booking can't be rebooked afterwards. A refund owed is never refused, but above
    $2,000 a supervisor must issue it (needs_approval). Returns a WriteResult.
    """
    return _write("issue_refund", f"/reservations/{pnr.upper()}/refunds", {"reason": reason}, runtime,
                  passenger_request, pnr)


class CompensationInput(BaseModel):
    pnr: str = PNR
    passenger_id: str = Field(description="The passenger's ID from get_reservation, e.g. P019808")
    kind: Literal["voucher", "miles"] = Field(description="A travel voucher in USD, or loyalty miles valued in USD")
    amount: float = Field(gt=0, description="Value in USD")
    passenger_request: str = PASSENGER_REQUEST


@tool(args_schema=CompensationInput)
def issue_compensation(pnr: str, passenger_id: str, kind: str, amount: float, passenger_request: str,
                       runtime: ToolRuntime) -> dict:
    """Give one passenger goodwill compensation (a voucher or miles). Goodwill is never owed.

    A write. The agent's own limit depends on the cause: none for weather, up to $150 per passenger
    when WiredPanda caused it. Above that, the answer is needs_approval. Returns a WriteResult.
    """
    return _write("issue_compensation", f"/reservations/{pnr.upper()}/compensation",
                  {"passenger_id": passenger_id, "kind": kind, "amount": amount}, runtime, passenger_request, pnr)


class CareVoucherInput(BaseModel):
    pnr: str = PNR
    passenger_id: str = Field(description="The passenger's ID from get_reservation")
    kind: Literal["meal", "hotel", "transport"] = Field(description="What the voucher pays for")
    amount: float = Field(gt=0, description="Value in USD, at most the rulebook's amount for this kind")


@tool(args_schema=CareVoucherInput)
def issue_care_voucher(pnr: str, passenger_id: str, kind: str, amount: float, runtime: ToolRuntime) -> dict:
    """Give one passenger a meal, hotel or transport voucher that the rulebook says they're owed.

    A write. Owed only when WiredPanda caused the disruption (check get_disruption): a meal after a
    long enough delay, a hotel and transport when the new flight is the next day. Never for weather.
    Give it to every passenger on the booking who is owed it, without being asked. Returns a WriteResult.
    """
    return _write("issue_care_voucher", f"/reservations/{pnr.upper()}/care-vouchers",
                  {"passenger_id": passenger_id, "kind": kind, "amount": amount}, runtime, pnr=pnr)


class ApprovalInput(BaseModel):
    action_type: Literal["refund", "compensation", "rebooking"] = Field(description="What needs approving")
    payload: dict = Field(description="The details a person needs to decide, e.g. {'pnr': 'MJA7N3', 'amount': 2400}")
    reason: str = Field(description="Why it needs a person, in one sentence")


@tool(args_schema=ApprovalInput)
def request_approval(action_type: str, payload: dict, reason: str, runtime: ToolRuntime) -> dict:
    """Ask a person (an ops supervisor) to approve an action the agent may not take on its own.

    A write: it files a request; it doesn't do the action. Use it after a needs_approval answer.
    Returns a WriteResult.
    """
    return _write("request_approval", "/approvals", {"action_type": action_type,
                                                     "payload": {**payload, "reason": reason}}, runtime,
                  pnr=payload.get("pnr"))


READ_TOOLS = [get_reservation, get_disruption, search_flights]  # the rulebook is in the system prompt
WRITE_TOOLS = [rebook_passenger, issue_refund, issue_compensation, issue_care_voucher, request_approval]
TOOLS = READ_TOOLS + WRITE_TOOLS
