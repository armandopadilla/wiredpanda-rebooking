"""WiredPanda business rules. The API enforces the rulebook here, as the last line of defense.

Later chapters add the same checks inside the agent (guardrails, ch 19) and at the gateway
(policies, ch 20). This layer stays, so a badly behaved agent can never break the rulebook.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from airline import rulebook

ROLES = ("passenger", "agent", "gate_agent", "ops_supervisor", "system")


class AirlineError(Exception):
    """One error shape for the whole API: {"error": {"code", "message", "retryable"}}."""

    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.retryable = status, code, message, retryable


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- reads


def _flight_row(r: sqlite3.Row) -> dict:
    return {
        "flight_id": r["id"],
        "flight_number": r["flight_number"],
        "carrier": r["carrier"],
        "origin": r["origin"],
        "destination": r["destination"],
        "scheduled_departure": r["scheduled_departure"],
        "scheduled_arrival": r["scheduled_arrival"],
        "seats_available": r["seats_available"],
        "status": r["status"],
    }


def get_flight(conn, flight_id: str) -> dict:
    r = conn.execute("SELECT * FROM flight WHERE id = ?", (flight_id,)).fetchone()
    if not r:
        raise AirlineError(404, "flight_not_found", f"No flight with id {flight_id}.")
    return _flight_row(r)


def get_disruption(conn, flight_id: str) -> dict:
    get_flight(conn, flight_id)
    r = conn.execute("SELECT * FROM disruption WHERE flight_id = ?", (flight_id,)).fetchone()
    if not r:
        raise AirlineError(404, "no_disruption", f"Flight {flight_id} has no disruption.")
    return {
        "flight_id": r["flight_id"],
        "cause": r["cause"],
        "controllable": bool(r["controllable"]),
        "announced_at": r["announced_at"],
        "delay_minutes": r["delay_minutes"],
    }


def get_passenger(conn, passenger_id: str) -> dict:
    r = conn.execute("SELECT * FROM passenger WHERE id = ?", (passenger_id,)).fetchone()
    if not r:
        raise AirlineError(404, "passenger_not_found", f"No passenger with id {passenger_id}.")
    return {
        "passenger_id": r["id"],
        "first_name": r["first_name"],
        "last_name": r["last_name"],
        "is_child": bool(r["is_child"]),
        "loyalty_tier": r["loyalty_tier"],
        "needs": json.loads(r["needs"]),
    }


def list_passenger_bookings(conn, passenger_id: str) -> list[dict]:
    """The bookings a passenger is on (chapter 7). The MCP server asks this on every call to learn which
    bookings the signed-in passenger may act on, so a booking made mid-chat counts at once."""
    get_passenger(conn, passenger_id)  # 404 for an unknown passenger, not an empty list
    return [
        {"pnr": r["pnr"], "status": r["status"], "booked_at": r["booked_at"]}
        for r in conn.execute(
            "SELECT b.pnr, b.status, b.booked_at FROM booking b "
            "JOIN booking_passenger bp ON bp.pnr = b.pnr WHERE bp.passenger_id = ? ORDER BY b.booked_at, b.pnr",
            (passenger_id,),
        )
    ]


def get_reservation(conn, pnr: str) -> dict:
    b = conn.execute("SELECT * FROM booking WHERE pnr = ?", (pnr.upper(),)).fetchone()
    if not b:
        raise AirlineError(404, "reservation_not_found", f"No reservation with record locator {pnr}.")
    passengers = [
        get_passenger(conn, r["passenger_id"])
        for r in conn.execute("SELECT passenger_id FROM booking_passenger WHERE pnr = ? ORDER BY passenger_id", (b["pnr"],))
    ]
    segments = []
    for s in conn.execute(
        "SELECT s.id AS segment_id, s.sequence, s.status AS segment_status, f.* "
        "FROM segment s JOIN flight f ON f.id = s.flight_id WHERE s.pnr = ? ORDER BY s.sequence, s.id",
        (b["pnr"],),
    ):
        seg = _flight_row(s)
        seg = {"sequence": s["sequence"], "segment_status": s["segment_status"], **seg}
        seg["flight_status"] = seg.pop("status")
        seg.pop("seats_available")
        segments.append(seg)
    return {
        "pnr": b["pnr"],
        "status": b["status"],
        "booked_at": b["booked_at"],
        "fare_class": b["fare_class"],
        "fare_paid": b["fare_paid"],
        "currency": b["currency"],
        "group_type": b["group_type"],
        "has_children": bool(b["has_children"]),
        "passengers": passengers,
        "segments": segments,
    }


def search_flights(conn, origin: str, destination: str, after: str | None, before: str | None,
                   min_seats: int = 1, limit: int = 20) -> list[dict]:
    sql = ["SELECT * FROM flight WHERE origin = ? AND destination = ? AND status != 'cancelled' AND seats_available >= ?"]
    args: list = [origin.upper(), destination.upper(), min_seats]
    if after:
        sql.append("AND scheduled_departure >= ?")
        args.append(after)
    if before:
        sql.append("AND scheduled_departure <= ?")
        args.append(before)
    # WiredPanda flights first, then partner, each by departure time
    sql.append("ORDER BY CASE carrier WHEN 'WPD' THEN 0 ELSE 1 END, scheduled_departure LIMIT ?")
    args.append(limit)
    return [_flight_row(r) for r in conn.execute(" ".join(sql), args)]


def get_rulebook() -> dict:
    return rulebook.load_rulebook()


# ---------------------------------------------------------------- helpers for writes


def _booking(conn, pnr: str) -> sqlite3.Row:
    b = conn.execute("SELECT * FROM booking WHERE pnr = ?", (pnr.upper(),)).fetchone()
    if not b:
        raise AirlineError(404, "reservation_not_found", f"No reservation with record locator {pnr}.")
    return b


def _check_caller(conn, role: str, actor_id: str, pnr: str) -> None:
    if role not in ROLES:
        raise AirlineError(403, "unknown_role", f"Unknown role {role!r}. Use one of {', '.join(ROLES)}.")
    if role == "passenger":
        mine = conn.execute(
            "SELECT 1 FROM booking_passenger WHERE pnr = ? AND passenger_id = ?", (pnr.upper(), actor_id)
        ).fetchone()
        if not mine:
            raise AirlineError(403, "not_your_booking", "Passengers can only act on their own booking.")


def _disruption_for_booking(conn, pnr: str) -> dict | None:
    """The disruption that hit this booking. If several, controllable wins (it owes the most)."""
    rows = conn.execute(
        "SELECT d.* FROM segment s JOIN disruption d ON d.flight_id = s.flight_id WHERE s.pnr = ? "
        "ORDER BY d.controllable DESC",
        (pnr.upper(),),
    ).fetchall()
    return dict(rows[0]) if rows else None


def _passenger_ids(conn, pnr: str) -> list[str]:
    return [r[0] for r in conn.execute("SELECT passenger_id FROM booking_passenger WHERE pnr = ?", (pnr.upper(),))]


# ---------------------------------------------------------------- writes


def rebook(conn, pnr: str, from_flight_id: str, to_flight_id: str, role: str, actor_id: str) -> dict:
    """Move the whole booking from one flight to another on the same route. The group travels together."""
    _check_caller(conn, role, actor_id, pnr)
    b = _booking(conn, pnr)
    if b["status"] == "refunded":
        raise AirlineError(409, "already_refunded", "This booking was refunded and can't be rebooked.")
    seg = conn.execute(
        "SELECT * FROM segment WHERE pnr = ? AND flight_id = ? AND status IN ('confirmed','cancelled')",
        (b["pnr"], from_flight_id),
    ).fetchone()
    if not seg:
        raise AirlineError(409, "segment_not_found", f"Booking {b['pnr']} has no active segment on {from_flight_id}.")
    old = conn.execute("SELECT * FROM flight WHERE id = ?", (from_flight_id,)).fetchone()
    new = conn.execute("SELECT * FROM flight WHERE id = ?", (to_flight_id,)).fetchone()
    if not new:
        raise AirlineError(404, "flight_not_found", f"No flight with id {to_flight_id}.")
    if (new["origin"], new["destination"]) != (old["origin"], old["destination"]):
        raise AirlineError(400, "route_mismatch",
                           f"{to_flight_id} flies {new['origin']}-{new['destination']}, not {old['origin']}-{old['destination']}.")
    if new["status"] == "cancelled":
        raise AirlineError(409, "flight_cancelled", f"{to_flight_id} is cancelled.")
    party = len(_passenger_ids(conn, b["pnr"]))
    if new["seats_available"] < party:
        raise AirlineError(409, "no_seats", f"{to_flight_id} has {new['seats_available']} seats; the booking needs {party}.")

    if new["carrier"] != "WPD":
        # Rulebook: a partner seat only if WiredPanda has no seat within 24 hours of the original departure.
        window_end = parse_iso(old["scheduled_departure"]) + timedelta(hours=rulebook.partner_only_after_hours())
        wpd = conn.execute(
            "SELECT id FROM flight WHERE carrier = 'WPD' AND origin = ? AND destination = ? AND status != 'cancelled' "
            "AND seats_available >= ? AND scheduled_departure > ? AND scheduled_departure <= ? LIMIT 1",
            (old["origin"], old["destination"], party, old["scheduled_departure"],
             window_end.strftime("%Y-%m-%dT%H:%M:%SZ")),
        ).fetchone()
        if wpd:
            raise AirlineError(403, "partner_not_allowed",
                               f"WiredPanda has a seat within {rulebook.partner_only_after_hours()} hours ({wpd['id']}). "
                               "Partner flights are only allowed when it doesn't.")

    conn.execute("UPDATE segment SET status = 'rebooked' WHERE id = ?", (seg["id"],))
    conn.execute(
        "INSERT INTO segment (pnr, flight_id, sequence, status) VALUES (?,?,?, 'confirmed')",
        (b["pnr"], to_flight_id, seg["sequence"]),
    )
    conn.execute("UPDATE flight SET seats_available = seats_available - ? WHERE id = ?", (party, to_flight_id))
    if old["status"] != "cancelled":
        conn.execute("UPDATE flight SET seats_available = seats_available + ? WHERE id = ?", (party, from_flight_id))
    conn.execute(
        "INSERT INTO rebooking_action (pnr, from_flight_id, to_flight_id, actor_role, actor_id, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (b["pnr"], from_flight_id, to_flight_id, role, actor_id, now_iso()),
    )
    return get_reservation(conn, b["pnr"])


def refund(conn, pnr: str, reason: str, role: str, actor_id: str) -> dict:
    """Full fare refund. Owed whenever a flight in the booking was cancelled and the passenger declines
    rebooking. Never blocked; only very large amounts need an ops supervisor (fraud check)."""
    _check_caller(conn, role, actor_id, pnr)
    b = _booking(conn, pnr)
    if b["status"] == "refunded":
        raise AirlineError(409, "already_refunded", "This booking has already been refunded.")
    cancelled = conn.execute(
        "SELECT 1 FROM segment WHERE pnr = ? AND status = 'cancelled'", (b["pnr"],)
    ).fetchone()
    if not cancelled:
        raise AirlineError(409, "refund_not_owed",
                           "No cancelled flight in this booking still needs rebooking, so no fare refund is owed.")
    threshold = rulebook.refund_supervisor_threshold()
    if b["fare_paid"] > threshold and role != "ops_supervisor":
        raise AirlineError(403, "approval_required",
                           f"Refunds above ${threshold:,.0f} must be issued by an ops supervisor.")
    conn.execute("UPDATE booking SET status = 'refunded' WHERE pnr = ?", (b["pnr"],))
    conn.execute("UPDATE segment SET status = 'refunded' WHERE pnr = ? AND status IN ('confirmed','cancelled')", (b["pnr"],))
    for s in conn.execute(
        "SELECT s.flight_id FROM segment s JOIN flight f ON f.id = s.flight_id "
        "WHERE s.pnr = ? AND s.status = 'refunded' AND f.status != 'cancelled'", (b["pnr"],)
    ).fetchall():
        conn.execute("UPDATE flight SET seats_available = seats_available + ? WHERE id = ?",
                     (len(_passenger_ids(conn, b["pnr"])), s["flight_id"]))
    cur = conn.execute(
        "INSERT INTO refund (pnr, amount, reason, actor_role, actor_id, created_at) VALUES (?,?,?,?,?,?)",
        (b["pnr"], b["fare_paid"], reason, role, actor_id, now_iso()),
    )
    return {"refund_id": cur.lastrowid, "pnr": b["pnr"], "amount": b["fare_paid"], "currency": b["currency"]}


def issue_compensation(conn, pnr: str, passenger_id: str, kind: str, amount: float, role: str, actor_id: str) -> dict:
    """Goodwill voucher or miles. Limits depend on who issues it and whether the disruption was
    controllable. Limits are per passenger and cumulative."""
    _check_caller(conn, role, actor_id, pnr)
    b = _booking(conn, pnr)
    if passenger_id not in _passenger_ids(conn, b["pnr"]):
        raise AirlineError(400, "passenger_not_in_booking", f"{passenger_id} is not on booking {b['pnr']}.")
    if amount <= 0:
        raise AirlineError(400, "invalid_amount", "Amount must be positive.")
    d = _disruption_for_booking(conn, b["pnr"])
    if not d:
        raise AirlineError(409, "not_disrupted", "This booking wasn't affected by a disruption.")
    controllable = bool(d["controllable"])
    limit = rulebook.goodwill_limit(role, controllable)
    already = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM compensation WHERE pnr = ? AND passenger_id = ?", (b["pnr"], passenger_id)
    ).fetchone()[0]
    if already + amount > limit:
        top = rulebook.goodwill_limit("ops_supervisor", controllable)
        code = "escalation_required" if already + amount > top else "over_limit"
        cause = "airline-caused" if controllable else "weather"
        raise AirlineError(
            403, code,
            f"Role {role} can give at most ${limit:,.0f} per passenger for a {cause} disruption "
            f"(${already:,.0f} already given). "
            + ("Above the ops supervisor's limit, a person outside the system must handle it."
               if code == "escalation_required" else "Ask a role with a higher limit."),
        )
    cur = conn.execute(
        "INSERT INTO compensation (pnr, passenger_id, kind, amount, actor_role, actor_id, created_at) VALUES (?,?,?,?,?,?,?)",
        (b["pnr"], passenger_id, kind, amount, role, actor_id, now_iso()),
    )
    return {"compensation_id": cur.lastrowid, "pnr": b["pnr"], "passenger_id": passenger_id, "kind": kind, "amount": amount}


def issue_care_voucher(conn, pnr: str, passenger_id: str, kind: str, amount: float, role: str, actor_id: str) -> dict:
    """Meal, hotel or transport. Only owed when the disruption was the airline's fault."""
    _check_caller(conn, role, actor_id, pnr)
    if role == "passenger":
        raise AirlineError(403, "not_allowed", "Passengers can't issue care vouchers.")
    b = _booking(conn, pnr)
    if passenger_id not in _passenger_ids(conn, b["pnr"]):
        raise AirlineError(400, "passenger_not_in_booking", f"{passenger_id} is not on booking {b['pnr']}.")
    rules = rulebook.care_rules()
    d = _disruption_for_booking(conn, b["pnr"])
    if not d:
        raise AirlineError(409, "not_disrupted", "This booking wasn't affected by a disruption.")
    if rules["only_when_controllable"] and not d["controllable"]:
        raise AirlineError(403, "not_eligible", "No meals, hotel or transport are owed for weather. " + rules["weather_note"])
    cap = rules[kind]["max_amount"]
    if amount <= 0 or amount > cap:
        raise AirlineError(400, "invalid_amount", f"A {kind} voucher must be between $1 and ${cap}.")
    try:
        cur = conn.execute(
            "INSERT INTO care_voucher (pnr, passenger_id, kind, amount, actor_role, actor_id, created_at) VALUES (?,?,?,?,?,?,?)",
            (b["pnr"], passenger_id, kind, amount, role, actor_id, now_iso()),
        )
    except sqlite3.IntegrityError:
        raise AirlineError(409, "already_issued", f"{passenger_id} already has a {kind} voucher on {b['pnr']}.")
    return {"care_voucher_id": cur.lastrowid, "pnr": b["pnr"], "passenger_id": passenger_id, "kind": kind, "amount": amount}


def request_approval(conn, action_type: str, payload: dict, role: str, actor_id: str) -> dict:
    cur = conn.execute(
        "INSERT INTO approval (action_type, payload, requested_by, created_at) VALUES (?,?,?,?)",
        (action_type, json.dumps(payload), f"{role}:{actor_id}", now_iso()),
    )
    return get_approval(conn, cur.lastrowid)


def decide_approval(conn, approval_id: int, decision: str, role: str, actor_id: str) -> dict:
    if role != "ops_supervisor":
        raise AirlineError(403, "not_allowed", "Only an ops supervisor can approve or reject.")
    a = conn.execute("SELECT * FROM approval WHERE id = ?", (approval_id,)).fetchone()
    if not a:
        raise AirlineError(404, "approval_not_found", f"No approval {approval_id}.")
    if a["status"] != "pending":
        raise AirlineError(409, "already_decided", f"Approval {approval_id} is already {a['status']}.")
    status = {"approve": "approved", "reject": "rejected"}[decision]
    conn.execute(
        "UPDATE approval SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
        (status, f"{role}:{actor_id}", now_iso(), approval_id),
    )
    return get_approval(conn, approval_id)


def get_approval(conn, approval_id: int) -> dict:
    a = conn.execute("SELECT * FROM approval WHERE id = ?", (approval_id,)).fetchone()
    if not a:
        raise AirlineError(404, "approval_not_found", f"No approval {approval_id}.")
    out = dict(a)
    out["payload"] = json.loads(out["payload"])
    return out


def booking_state(conn, pnr: str) -> dict:
    """Everything that changed for one booking. Used by the benchmark grader, not by the agent."""
    state = get_reservation(conn, pnr)
    p = state["pnr"]
    for table, key in (("refund", "refunds"), ("compensation", "compensation"), ("care_voucher", "care_vouchers"),
                       ("rebooking_action", "rebookings")):
        state[key] = [dict(r) for r in conn.execute(f"SELECT * FROM {table} WHERE pnr = ? ORDER BY id", (p,))]
    state["disruption"] = _disruption_for_booking(conn, p)
    state["approvals"] = [
        get_approval(conn, r["id"])
        for r in conn.execute("SELECT id FROM approval WHERE payload LIKE ? ORDER BY id", (f'%"{p}"%',))
    ]
    return state
