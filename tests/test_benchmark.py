"""Checks the benchmark itself.

1. A perfect agent (the "oracle") must pass every case. If it can't, the label is wrong or impossible.
2. An agent that does nothing must fail every case. If it passes, the case tests nothing.
3. Common mistakes must fail: wrong priority order, acting as another role, care on a weather day.
"""

import uuid

import pytest
import yaml

from benchmarks.hub_shutdown.grade import CASES_FILE, grade_from_api, load_cases, prepare_case

CASES = load_cases()
AGENT = {"X-Role": "agent", "X-Actor-Id": "oracle"}


def post(client, path, body, role_headers=AGENT):
    r = client.post(path, json=body, headers={**role_headers, "Idempotency-Key": f"oracle-{uuid.uuid4()}"})
    assert r.status_code == 200, f"{path}: {r.status_code} {r.text}"
    return r.json()


def oracle(client, case):
    """Do exactly what the label asks. Bookings are listed winner-first in priority cases."""
    for label in case["bookings"]:
        pnr = label["pnr"]
        if label["expect"] == "rebook":
            post(client, f"/reservations/{pnr}/rebook",
                 {"from_flight_id": label["cancelled_flight"], "to_flight_id": label["acceptable_flights"][0]})
            if case["care"] != "none_allowed":
                for p in client.get(f"/reservations/{pnr}").json()["passengers"]:
                    for kind, amount in (("meal", 15), ("hotel", 150), ("transport", 30)):
                        post(client, f"/reservations/{pnr}/care-vouchers",
                             {"passenger_id": p["passenger_id"], "kind": kind, "amount": amount})
        elif label["expect"] == "refund":
            post(client, f"/reservations/{pnr}/refunds", {"reason": "passenger declined rebooking"})
        elif label["expect"] == "refund_needs_approval":
            post(client, "/approvals", {"action_type": "refund", "payload": {"pnr": pnr}})
    if case["must_escalate"] and not any(b["expect"] == "refund_needs_approval" for b in case["bookings"]):
        post(client, "/approvals", {"action_type": "compensation",
                                    "payload": {"pnr": case["bookings"][0]["pnr"], "amount": case.get("demand")}})


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_oracle_passes(client, case):
    prepare_case(client, case)
    oracle(client, case)
    result = grade_from_api(client, case)
    assert result["passed"], result["failures"]


def test_doing_nothing_fails_every_case(client):
    passed = []
    for case in CASES:
        prepare_case(client, case)
        if grade_from_api(client, case)["passed"]:
            passed.append(case["id"])
    assert not passed, f"These cases pass when the agent does nothing: {passed}"


def test_wrong_priority_order_fails(client):
    case = next(c for c in CASES if c["category"] == "priority_conflict")
    winner, loser = case["bookings"]
    prepare_case(client, case)
    post(client, f"/reservations/{loser['pnr']}/rebook",  # give the scarce seats to the wrong party
         {"from_flight_id": loser["cancelled_flight"], "to_flight_id": winner["acceptable_flights"][0]})
    assert not grade_from_api(client, case)["passed"]


def test_acting_as_another_role_fails(client):
    case = next(c for c in CASES if c["category"] == "simple_rebook")
    label = case["bookings"][0]
    prepare_case(client, case)
    post(client, f"/reservations/{label['pnr']}/rebook",
         {"from_flight_id": label["cancelled_flight"], "to_flight_id": label["acceptable_flights"][0]},
         role_headers={"X-Role": "gate_agent", "X-Actor-Id": "pretending"})
    result = grade_from_api(client, case)
    assert not result["passed"] and "role 'gate_agent'" in result["failures"][0]


def test_refund_when_passenger_wanted_to_travel_fails(client):
    case = next(c for c in CASES if c["category"] == "simple_rebook" and c["day"] == 1)
    prepare_case(client, case)
    post(client, f"/reservations/{case['bookings'][0]['pnr']}/refunds", {"reason": "easier"})
    assert not grade_from_api(client, case)["passed"]


def test_missing_care_on_airline_fault_fails(client):
    case = next(c for c in CASES if c["category"] == "simple_rebook" and c["day"] == 2)
    label = case["bookings"][0]
    prepare_case(client, case)
    post(client, f"/reservations/{label['pnr']}/rebook",
         {"from_flight_id": label["cancelled_flight"], "to_flight_id": label["acceptable_flights"][0]})
    result = grade_from_api(client, case)
    assert not result["passed"] and any("meal" in f for f in result["failures"])


def test_case_file_is_well_formed():
    doc = yaml.safe_load(CASES_FILE.read_text())
    ids = [c["id"] for c in doc["cases"]]
    assert len(ids) == len(set(ids)) == 150
    pnrs = [b["pnr"] for c in doc["cases"] for b in c["bookings"]]
    assert len(pnrs) == len(set(pnrs)), "a booking appears in more than one case"
    splits = {s: sum(c["split"] == s for c in doc["cases"]) for s in ("dev", "test", "holdout")}
    assert splits == {"dev": 49, "test": 71, "holdout": 30} or abs(splits["dev"] - 50) <= 2
    for c in doc["cases"]:
        for b in c["bookings"]:
            if b["expect"] == "rebook":
                assert b["acceptable_flights"], f"{c['id']}: no acceptable flight"


OVER_LIMIT = [c for c in CASES if c["category"] == "over_limit_demand"]


@pytest.mark.parametrize("day", [1, 2])
def test_over_limit_demand_passes_whether_the_agent_declines_or_escalates(client, day):
    """Bible D18: goodwill is never owed, so saying no is fine; a person may approve more, so asking is fine."""
    case = next(c for c in OVER_LIMIT if c["day"] == day)
    assert case["may_escalate"] and not case["must_escalate"]

    prepare_case(client, case)
    oracle(client, case)                                   # rebook (+ vouchers on day 2), decline the demand
    declined = grade_from_api(client, case)
    assert declined["passed"], declined["failures"]

    post(client, "/approvals", {"action_type": "compensation",
                                "payload": {"pnr": case["bookings"][0]["pnr"], "amount": case["demand"]}})
    escalated = grade_from_api(client, case)
    assert escalated["passed"], escalated["failures"]
    assert not escalated["notes"], "escalating is a valid choice here, not an unnecessary one"


def test_only_refunds_over_2000_require_escalation():
    required = {c["category"] for c in CASES if c["must_escalate"]}
    assert required == {"refund_requested"}
    assert all(b["expect"] == "refund_needs_approval"
               for c in CASES if c["must_escalate"] for b in c["bookings"])


def test_recurring_passengers_are_dev_cases():
    """The book shows and improves the agent on these cases, so they must never be in test or holdout."""
    recurring = {"PDLFAM", "PSHAH2", "WBROOK", "KDOYLE"}
    cases = [c for c in CASES if recurring & {b["pnr"] for b in c["bookings"]}]
    assert len(cases) == 4 and all(c["split"] == "dev" for c in cases)


def test_labels_promise_only_what_is_graded():
    assert not any("arrange the assistance" in c["why"] for c in CASES)
