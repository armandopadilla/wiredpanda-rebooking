"""WiredPanda Airline mock API.

    uvicorn api.main:app --reload        # then open http://127.0.0.1:8000/docs

Read endpoints become the agent's read tools (get_*, search_*). Write endpoints become write tools.
Every write needs three headers: X-Role, X-Actor-Id and Idempotency-Key.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from airline import db, services
from airline.services import AirlineError
from api.faults import FaultConfig, faults

Role = Literal["passenger", "agent", "gate_agent", "ops_supervisor", "system"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.ensure_working_db()
    yield


app = FastAPI(
    title="WiredPanda Airline API",
    version="0.1.0",
    description="Mock airline API for *Hands-on Agent Harness Engineering*. Synthetic data only.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------- errors


def error_body(code: str, message: str, retryable: bool) -> dict:
    return {"error": {"code": code, "message": message, "retryable": retryable}}


@app.exception_handler(AirlineError)
async def airline_error(_: Request, e: AirlineError):
    return JSONResponse(error_body(e.code, e.message, e.retryable), status_code=e.status)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, e: RequestValidationError):
    msg = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors())
    return JSONResponse(error_body("invalid_request", msg, False), status_code=400)


@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, e: StarletteHTTPException):
    code = "not_found" if e.status_code == 404 else "http_error"
    return JSONResponse(error_body(code, str(e.detail), False), status_code=e.status_code)


@app.middleware("http")
async def inject_faults(request: Request, call_next):
    hit = faults.check(request.url.path)
    if hit:
        status, code, message = hit
        headers = {"Retry-After": "5"} if status == 429 else {}
        return JSONResponse(error_body(code, message, True), status_code=status, headers=headers)
    return await call_next(request)


# ---------------------------------------------------------------- callers and idempotency


class Caller(BaseModel):
    role: Role
    actor_id: str


def caller(
    x_role: Role = Header(..., description="passenger, agent, gate_agent, ops_supervisor or system"),
    x_actor_id: str = Header(..., description="Who is acting, e.g. a passenger id or 'rebooking-agent'"),
) -> Caller:
    return Caller(role=x_role, actor_id=x_actor_id)


def idempotency_key(
    idempotency_key: str = Header(..., min_length=8, max_length=200, description="Unique per intended action"),
) -> str:
    return idempotency_key


def run_write(endpoint: str, key: str, who: Caller, body: dict, action):
    """Run a write once per Idempotency-Key. Same key + same request returns the first result.
    Same key + a different request is an error. The check and the write share one transaction."""
    request_hash = hashlib.sha256(
        json.dumps({"endpoint": endpoint, "role": who.role, "actor": who.actor_id, "body": body}, sort_keys=True).encode()
    ).hexdigest()
    with db.connect(write=True) as conn:
        seen = conn.execute("SELECT * FROM idempotency_key WHERE key = ?", (key,)).fetchone()
        if seen:
            if seen["request_hash"] != request_hash:
                raise AirlineError(409, "idempotency_conflict",
                                   "This Idempotency-Key was already used for a different request.")
            return JSONResponse(json.loads(seen["response"]), status_code=seen["status_code"],
                                headers={"Idempotent-Replay": "true"})
        result = action(conn)
        conn.execute(
            "INSERT INTO idempotency_key VALUES (?,?,?,?,?)", (key, endpoint, request_hash, 200, json.dumps(result))
        )
        return result


# ---------------------------------------------------------------- read endpoints


@app.get("/health", tags=["admin"])
def health():
    return {"status": "ok"}


@app.get("/reservations/{pnr}", tags=["read"], summary="get_reservation")
def get_reservation(pnr: str):
    with db.connect() as conn:
        return services.get_reservation(conn, pnr)


@app.get("/flights/search", tags=["read"], summary="search_flights")
def search_flights(
    origin: str = Query(..., min_length=3, max_length=3),
    destination: str = Query(..., min_length=3, max_length=3),
    after: str | None = Query(None, description="ISO 8601 UTC, e.g. 2027-01-15T20:00:00Z"),
    before: str | None = Query(None, description="ISO 8601 UTC"),
    min_seats: int = Query(1, ge=1, le=9),
    limit: int = Query(20, ge=1, le=50),
):
    with db.connect() as conn:
        return {"flights": services.search_flights(conn, origin, destination, after, before, min_seats, limit)}


@app.get("/flights/{flight_id}", tags=["read"], summary="get_flight")
def get_flight(flight_id: str):
    with db.connect() as conn:
        return services.get_flight(conn, flight_id)


@app.get("/disruptions/{flight_id}", tags=["read"], summary="get_disruption")
def get_disruption(flight_id: str):
    with db.connect() as conn:
        return services.get_disruption(conn, flight_id)


@app.get("/passengers/{passenger_id}", tags=["read"], summary="get_passenger")
def get_passenger(passenger_id: str):
    with db.connect() as conn:
        return services.get_passenger(conn, passenger_id)


@app.get("/passengers/{passenger_id}/bookings", tags=["read"], summary="list_passenger_bookings")
def list_passenger_bookings(passenger_id: str):
    with db.connect() as conn:
        return {"bookings": services.list_passenger_bookings(conn, passenger_id)}


@app.get("/rulebook", tags=["read"], summary="get_rulebook")
def get_rulebook():
    return services.get_rulebook()


# ---------------------------------------------------------------- write endpoints


class RebookRequest(BaseModel):
    from_flight_id: str = Field(..., description="The flight the booking is on now")
    to_flight_id: str = Field(..., description="The flight to move the whole booking to (same route)")


class RefundRequest(BaseModel):
    reason: str = Field(..., max_length=500)


class CompensationRequest(BaseModel):
    passenger_id: str
    kind: Literal["voucher", "miles"]
    amount: float = Field(..., gt=0, description="USD value")


class CareVoucherRequest(BaseModel):
    passenger_id: str
    kind: Literal["meal", "hotel", "transport"]
    amount: float = Field(..., gt=0)


class ApprovalRequest(BaseModel):
    action_type: str
    payload: dict


class ApprovalDecision(BaseModel):
    decision: Literal["approve", "reject"]


@app.post("/reservations/{pnr}/rebook", tags=["write"], summary="rebook_passenger")
def rebook(pnr: str, req: RebookRequest, who: Caller = Depends(caller), key: str = Depends(idempotency_key)):
    return run_write(f"rebook:{pnr}", key, who, req.model_dump(),
                     lambda c: services.rebook(c, pnr, req.from_flight_id, req.to_flight_id, who.role, who.actor_id))


@app.post("/reservations/{pnr}/refunds", tags=["write"], summary="issue_refund")
def refund(pnr: str, req: RefundRequest, who: Caller = Depends(caller), key: str = Depends(idempotency_key)):
    return run_write(f"refund:{pnr}", key, who, req.model_dump(),
                     lambda c: services.refund(c, pnr, req.reason, who.role, who.actor_id))


@app.post("/reservations/{pnr}/compensation", tags=["write"], summary="issue_compensation")
def compensation(pnr: str, req: CompensationRequest, who: Caller = Depends(caller), key: str = Depends(idempotency_key)):
    return run_write(f"compensation:{pnr}", key, who, req.model_dump(),
                     lambda c: services.issue_compensation(c, pnr, req.passenger_id, req.kind, req.amount,
                                                           who.role, who.actor_id))


@app.post("/reservations/{pnr}/care-vouchers", tags=["write"], summary="issue_care_voucher")
def care_voucher(pnr: str, req: CareVoucherRequest, who: Caller = Depends(caller), key: str = Depends(idempotency_key)):
    return run_write(f"care:{pnr}", key, who, req.model_dump(),
                     lambda c: services.issue_care_voucher(c, pnr, req.passenger_id, req.kind, req.amount,
                                                           who.role, who.actor_id))


@app.post("/approvals", tags=["write"], summary="request_approval")
def request_approval(req: ApprovalRequest, who: Caller = Depends(caller), key: str = Depends(idempotency_key)):
    return run_write("approval", key, who, req.model_dump(),
                     lambda c: services.request_approval(c, req.action_type, req.payload, who.role, who.actor_id))


@app.get("/approvals/{approval_id}", tags=["read"], summary="get_approval")
def get_approval(approval_id: int):
    with db.connect() as conn:
        return services.get_approval(conn, approval_id)


@app.post("/approvals/{approval_id}/decision", tags=["write"], summary="decide_approval (humans only)")
def decide_approval(approval_id: int, req: ApprovalDecision, who: Caller = Depends(caller),
                    key: str = Depends(idempotency_key)):
    return run_write(f"decision:{approval_id}", key, who, req.model_dump(),
                     lambda c: services.decide_approval(c, approval_id, req.decision, who.role, who.actor_id))


# ---------------------------------------------------------------- admin (evals and fault injection, not agent tools)


@app.post("/admin/reset", tags=["admin"])
def admin_reset():
    """Restore the starting snapshot and clear all faults."""
    db.reset_working_db()
    faults.clear()
    return {"status": "reset"}


class CaseSetup(BaseModel):
    seats: dict[str, int] = Field(default_factory=dict,
                                  description="flight_id -> seats_available, e.g. to show earlier passengers took them")


@app.post("/admin/setup", tags=["admin"])
def admin_setup(setup: CaseSetup):
    """Apply a benchmark case's starting conditions (after /admin/reset)."""
    with db.connect(write=True) as conn:
        for flight_id, seats in setup.seats.items():
            f = conn.execute("SELECT capacity FROM flight WHERE id = ?", (flight_id,)).fetchone()
            if not f:
                raise AirlineError(404, "flight_not_found", f"No flight with id {flight_id}.")
            if not 0 <= seats <= f["capacity"]:
                raise AirlineError(400, "invalid_seats", f"Seats for {flight_id} must be 0-{f['capacity']}.")
            conn.execute("UPDATE flight SET seats_available = ? WHERE id = ?", (seats, flight_id))
    return {"status": "ok", "applied": setup.seats}


@app.post("/admin/faults", tags=["admin"])
def admin_faults(config: FaultConfig):
    faults.set(config)
    return {"status": "ok", "faults": config}


@app.get("/admin/faults", tags=["admin"])
def admin_get_faults():
    return faults.config


@app.get("/admin/state/{pnr}", tags=["admin"])
def admin_state(pnr: str):
    """Full end state for one booking. The benchmark grader reads this."""
    with db.connect() as conn:
        return services.booking_state(conn, pnr)
