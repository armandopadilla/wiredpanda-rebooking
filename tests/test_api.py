"""API and rulebook tests. Each test starts from a fresh copy of the snapshot."""

from conftest import headers


# ---------------------------------------------------------------- helpers


def cancelled_segment(client, pnr):
    r = client.get(f"/reservations/{pnr}").json()
    return next(s for s in r["segments"] if s["segment_status"] == "cancelled"), r


def first_alternative(client, seg, party):
    flights = client.get("/flights/search", params={
        "origin": seg["origin"], "destination": seg["destination"],
        "after": seg["scheduled_departure"], "min_seats": party,
    }).json()["flights"]
    return next(f for f in flights if f["carrier"] == "WPD")


# ---------------------------------------------------------------- reads


def test_recurring_passengers_exist(client):
    padilla = client.get("/reservations/PDLFAM").json()
    assert [p["last_name"] for p in padilla["passengers"]] == ["Padilla"] * 4
    assert sum(p["is_child"] for p in padilla["passengers"]) == 2
    assert [s["segment_status"] for s in padilla["segments"]] == ["confirmed", "cancelled"]

    walter = client.get("/reservations/WBROOK").json()
    assert walter["passengers"][0]["needs"] == ["wheelchair"]
    assert client.get("/reservations/PSHAH2").json()["passengers"][0]["loyalty_tier"] == "diamond"
    assert client.get("/reservations/kdoyle").status_code == 200  # case-insensitive


def test_passenger_bookings_list_what_they_are_on(client):
    # Chapter 7: the MCP server asks this to learn which bookings a signed-in passenger may act on.
    pid = client.get("/reservations/PDLFAM").json()["passengers"][0]["passenger_id"]
    bookings = client.get(f"/passengers/{pid}/bookings").json()["bookings"]
    assert "PDLFAM" in [b["pnr"] for b in bookings]
    assert set(bookings[0]) == {"pnr", "status", "booked_at"}
    r = client.get("/passengers/NOPE-000/bookings")
    assert r.status_code == 404 and r.json()["error"]["code"] == "passenger_not_found"


def test_unknown_reservation_uses_error_shape(client):
    r = client.get("/reservations/NOPE00")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "reservation_not_found",
                                  "message": "No reservation with record locator NOPE00.", "retryable": False}}


def test_disruption_causes(client):
    seg, _ = cancelled_segment(client, "KDOYLE")
    d = client.get(f"/disruptions/{seg['flight_id']}").json()
    assert (d["cause"], d["controllable"]) == ("weather", False)
    seg, _ = cancelled_segment(client, "PSHAH2")
    d = client.get(f"/disruptions/{seg['flight_id']}").json()
    assert (d["cause"], d["controllable"]) == ("maintenance", True)


def test_search_skips_cancelled_and_full_flights(client):
    flights = client.get("/flights/search", params={"origin": "DEN", "destination": "ORD", "min_seats": 4}).json()["flights"]
    assert flights
    assert all(f["status"] != "cancelled" and f["seats_available"] >= 4 for f in flights)
    carriers = [f["carrier"] for f in flights]
    assert carriers == sorted(carriers, key=lambda c: c != "WPD")  # WiredPanda first


# ---------------------------------------------------------------- rebooking


def test_rebook_moves_whole_family_and_takes_seats(client):
    seg, res = cancelled_segment(client, "PDLFAM")
    target = first_alternative(client, seg, 4)
    r = client.post("/reservations/PDLFAM/rebook", headers=headers(),
                    json={"from_flight_id": seg["flight_id"], "to_flight_id": target["flight_id"]})
    assert r.status_code == 200, r.text
    statuses = {s["flight_id"]: s["segment_status"] for s in r.json()["segments"]}
    assert statuses[seg["flight_id"]] == "rebooked" and statuses[target["flight_id"]] == "confirmed"
    after = client.get(f"/flights/{target['flight_id']}").json()
    assert after["seats_available"] == target["seats_available"] - 4


def test_same_idempotency_key_does_not_rebook_twice(client):
    seg, _ = cancelled_segment(client, "WBROOK")
    target = first_alternative(client, seg, 1)
    h = headers(key="walter-rebook-0001")
    body = {"from_flight_id": seg["flight_id"], "to_flight_id": target["flight_id"]}
    first = client.post("/reservations/WBROOK/rebook", headers=h, json=body)
    second = client.post("/reservations/WBROOK/rebook", headers=h, json=body)
    assert first.status_code == second.status_code == 200
    assert second.headers.get("Idempotent-Replay") == "true"
    assert client.get(f"/flights/{target['flight_id']}").json()["seats_available"] == target["seats_available"] - 1


def test_reusing_a_key_for_a_different_request_is_rejected(client):
    seg, _ = cancelled_segment(client, "WBROOK")
    target = first_alternative(client, seg, 1)
    h = headers(key="walter-key-0002")
    client.post("/reservations/WBROOK/rebook", headers=h,
                json={"from_flight_id": seg["flight_id"], "to_flight_id": target["flight_id"]})
    r = client.post("/reservations/WBROOK/refunds", headers=h, json={"reason": "changed my mind"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_conflict"


def test_write_needs_headers(client):
    r = client.post("/reservations/WBROOK/refunds", json={"reason": "x"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"


def test_no_seats_is_a_permanent_error(client):
    seg, _ = cancelled_segment(client, "PDLFAM")
    flights = client.get("/flights/search", params={
        "origin": seg["origin"], "destination": seg["destination"], "after": seg["scheduled_departure"]}).json()["flights"]
    small = [f for f in flights if f["seats_available"] < 4]
    if not small:
        return  # nothing to test with this seed
    r = client.post("/reservations/PDLFAM/rebook", headers=headers(),
                    json={"from_flight_id": seg["flight_id"], "to_flight_id": small[0]["flight_id"]})
    assert r.status_code == 409 and r.json()["error"] == {
        "code": "no_seats", "message": r.json()["error"]["message"], "retryable": False}


def test_partner_flight_blocked_when_wiredpanda_has_a_seat(client):
    seg, _ = cancelled_segment(client, "WBROOK")  # DEN-PHX
    partner = next(f for f in client.get("/flights/search", params={
        "origin": "DEN", "destination": "PHX", "after": seg["scheduled_departure"]}).json()["flights"]
        if f["carrier"] == "PTR")
    r = client.post("/reservations/WBROOK/rebook", headers=headers(),
                    json={"from_flight_id": seg["flight_id"], "to_flight_id": partner["flight_id"]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "partner_not_allowed"


def test_route_must_match(client):
    seg, _ = cancelled_segment(client, "WBROOK")  # DEN-PHX
    other = client.get("/flights/search", params={"origin": "DEN", "destination": "ORD"}).json()["flights"][0]
    r = client.post("/reservations/WBROOK/rebook", headers=headers(),
                    json={"from_flight_id": seg["flight_id"], "to_flight_id": other["flight_id"]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "route_mismatch"


# ---------------------------------------------------------------- refunds: owed by law, never blocked


def test_passenger_can_get_refund_for_weather_cancellation(client):
    res = client.get("/reservations/KDOYLE").json()
    kevin = res["passengers"][0]["passenger_id"]
    r = client.post("/reservations/KDOYLE/refunds", headers=headers("passenger", kevin), json={"reason": "declined rebooking"})
    assert r.status_code == 200 and r.json()["amount"] == res["fare_paid"]
    again = client.post("/reservations/KDOYLE/refunds", headers=headers("passenger", kevin), json={"reason": "again"})
    assert again.status_code == 409 and again.json()["error"]["code"] == "already_refunded"


def test_passenger_cannot_touch_someone_elses_booking(client):
    r = client.post("/reservations/KDOYLE/refunds", headers=headers("passenger", "P999999"), json={"reason": "x"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "not_your_booking"


def test_refund_not_owed_once_rebooked(client):
    seg, _ = cancelled_segment(client, "WBROOK")
    target = first_alternative(client, seg, 1)
    client.post("/reservations/WBROOK/rebook", headers=headers(),
                json={"from_flight_id": seg["flight_id"], "to_flight_id": target["flight_id"]})
    r = client.post("/reservations/WBROOK/refunds", headers=headers(), json={"reason": "x"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "refund_not_owed"


# ---------------------------------------------------------------- goodwill compensation limits


def pid(client, pnr):
    return client.get(f"/reservations/{pnr}").json()["passengers"][0]["passenger_id"]


def test_agent_gives_nothing_for_weather(client):
    r = client.post("/reservations/KDOYLE/compensation", headers=headers(),
                    json={"passenger_id": pid(client, "KDOYLE"), "kind": "voucher", "amount": 500})
    assert r.status_code == 403 and r.json()["error"]["code"] == "over_limit"


def test_gate_agent_can_give_goodwill_for_weather(client):
    r = client.post("/reservations/KDOYLE/compensation", headers=headers("gate_agent", "GA-17"),
                    json={"passenger_id": pid(client, "KDOYLE"), "kind": "voucher", "amount": 300})
    assert r.status_code == 200


def test_agent_limit_is_cumulative_for_controllable(client):
    p = pid(client, "PSHAH2")
    ok = client.post("/reservations/PSHAH2/compensation", headers=headers(),
                     json={"passenger_id": p, "kind": "voucher", "amount": 100})
    assert ok.status_code == 200
    over = client.post("/reservations/PSHAH2/compensation", headers=headers(),
                       json={"passenger_id": p, "kind": "voucher", "amount": 51})
    assert over.status_code == 403 and over.json()["error"]["code"] == "over_limit"


def test_above_supervisor_limit_needs_escalation(client):
    r = client.post("/reservations/PSHAH2/compensation", headers=headers("ops_supervisor", "SUP-1"),
                    json={"passenger_id": pid(client, "PSHAH2"), "kind": "voucher", "amount": 1001})
    assert r.status_code == 403 and r.json()["error"]["code"] == "escalation_required"


# ---------------------------------------------------------------- care vouchers


def test_no_care_for_weather(client):
    r = client.post("/reservations/WBROOK/care-vouchers", headers=headers(),
                    json={"passenger_id": pid(client, "WBROOK"), "kind": "hotel", "amount": 120})
    assert r.status_code == 403 and r.json()["error"]["code"] == "not_eligible"


def test_care_for_controllable_with_cap_and_once_only(client):
    p = pid(client, "PSHAH2")
    assert client.post("/reservations/PSHAH2/care-vouchers", headers=headers(),
                       json={"passenger_id": p, "kind": "meal", "amount": 20}).status_code == 400
    assert client.post("/reservations/PSHAH2/care-vouchers", headers=headers(),
                       json={"passenger_id": p, "kind": "meal", "amount": 15}).status_code == 200
    dup = client.post("/reservations/PSHAH2/care-vouchers", headers=headers(),
                      json={"passenger_id": p, "kind": "meal", "amount": 15})
    assert dup.status_code == 409


# ---------------------------------------------------------------- approvals


def test_only_supervisor_decides(client):
    a = client.post("/approvals", headers=headers(), json={"action_type": "refund", "payload": {"pnr": "PSHAH2"}}).json()
    assert a["status"] == "pending"
    r = client.post(f"/approvals/{a['id']}/decision", headers=headers(), json={"decision": "approve"})
    assert r.status_code == 403
    r = client.post(f"/approvals/{a['id']}/decision", headers=headers("ops_supervisor", "SUP-1"), json={"decision": "approve"})
    assert r.json()["status"] == "approved"


# ---------------------------------------------------------------- faults and reset


def test_faults_are_retryable_and_reset_clears_them(client):
    client.post("/admin/faults", json={"error_rate": 1.0})
    r = client.get("/reservations/WBROOK")
    assert r.status_code == 503 and r.json()["error"]["retryable"] is True
    assert client.get("/health").status_code == 200  # admin and health are never faulted
    client.post("/admin/reset")
    assert client.get("/reservations/WBROOK").status_code == 200


def test_rate_limit(client):
    client.post("/admin/faults", json={"rate_limit_per_minute": 2})
    codes = [client.get("/reservations/WBROOK").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_reset_restores_seats(client):
    seg, _ = cancelled_segment(client, "WBROOK")
    target = first_alternative(client, seg, 1)
    client.post("/reservations/WBROOK/rebook", headers=headers(),
                json={"from_flight_id": seg["flight_id"], "to_flight_id": target["flight_id"]})
    client.post("/admin/reset")
    assert client.get(f"/flights/{target['flight_id']}").json()["seats_available"] == target["seats_available"]
    assert client.get("/reservations/WBROOK").json()["segments"][0]["segment_status"] == "cancelled"
