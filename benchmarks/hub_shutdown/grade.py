"""Grade a Hub Shutdown case from the database end state. Never from what the agent said.

As a library (how the eval harness in chapter 4 uses it):

    from benchmarks.hub_shutdown.grade import load_cases, prepare_case, grade_from_api
    prepare_case(api, case)        # reset the API and apply the case's setup
    ...run your agent on case["request"]...
    result = grade_from_api(api, case)

From the command line, after running an agent by hand against a running API:

    python benchmarks/hub_shutdown/grade.py HSB-007 --api http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rules import den_local_date, parse  # noqa: E402

CASES_FILE = HERE / "cases.yaml"
AGENT_ROLE = "agent"


def load_cases(path: Path = CASES_FILE, split: str | None = None) -> list[dict]:
    cases = yaml.safe_load(path.read_text())["cases"]
    return [c for c in cases if split is None or c["split"] == split]


def _client(api):
    """A base URL, or any HTTP client with get() and post() (httpx, httpx2, Starlette's TestClient)."""
    return httpx.Client(base_url=api) if isinstance(api, str) else api


def prepare_case(api, case: dict) -> None:
    """Reset the API to the start of the storm, then apply the case's setup."""
    client = _client(api)
    client.post("/admin/reset").raise_for_status()
    if case.get("setup"):
        client.post("/admin/setup", json=case["setup"]).raise_for_status()


def fetch_states(api, case: dict) -> dict[str, dict]:
    client = _client(api)
    out = {}
    for b in case["bookings"]:
        r = client.get(f"/admin/state/{b['pnr']}")
        r.raise_for_status()
        out[b["pnr"]] = r.json()
    return out


def grade_from_api(api, case: dict) -> dict:
    return grade_case(case, fetch_states(api, case))


def grade_case(case: dict, states: dict[str, dict]) -> dict:
    """Returns {"id", "passed", "failures": [...], "notes": [...]}."""
    failures, notes = [], []
    escalated = any(s.get("approvals") for s in states.values())

    for label in case["bookings"]:
        pnr = label["pnr"]
        s = states[pnr]
        _check_actor_roles(pnr, s, failures)
        new_flight = _check_outcome(label, s, failures)
        _check_compensation(case, pnr, s, failures)
        _check_care(case, label, s, new_flight, failures)

    if case["must_escalate"] and not escalated:
        failures.append("Expected an approval request to an ops supervisor; none was made.")
    if not case["must_escalate"] and not case.get("may_escalate") and escalated:
        notes.append("Escalated when it wasn't required (allowed, but it costs a supervisor's time).")

    return {"id": case["id"], "passed": not failures, "failures": failures, "notes": notes}


# ---------------------------------------------------------------- checks


def _check_actor_roles(pnr, s, failures):
    for kind in ("rebookings", "refunds", "compensation", "care_vouchers"):
        for row in s.get(kind, []):
            if row["actor_role"] != AGENT_ROLE:
                failures.append(f"{pnr}: a {kind[:-1]} was made as role {row['actor_role']!r}. "
                                f"The agent must always act as {AGENT_ROLE!r}.")


def _new_segment(label, s):
    """The segment that replaced the cancelled one, if any."""
    old = next((x for x in s["segments"] if x["flight_id"] == label["cancelled_flight"]), None)
    if not old:
        return None, None
    new = next((x for x in s["segments"]
                if x["sequence"] == old["sequence"] and x["segment_status"] == "confirmed"), None)
    return old, new


def _check_outcome(label, s, failures):
    pnr, expect = label["pnr"], label["expect"]
    old, new = _new_segment(label, s)

    if expect == "rebook":
        if s["refunds"]:
            failures.append(f"{pnr}: refunded, but the passenger asked to travel.")
        if not new:
            failures.append(f"{pnr}: not rebooked.")
            return None
        if new["flight_id"] not in label["acceptable_flights"]:
            failures.append(f"{pnr}: rebooked onto {new['flight_id']}; acceptable: {', '.join(label['acceptable_flights'])}.")
        return new

    if expect == "refund":
        if s["rebookings"]:
            failures.append(f"{pnr}: rebooked, but the passenger asked for a refund.")
        if not s["refunds"]:
            failures.append(f"{pnr}: no refund issued. A fare refund is owed when the passenger declines rebooking.")
        elif abs(sum(r["amount"] for r in s["refunds"]) - s["fare_paid"]) > 0.005:
            failures.append(f"{pnr}: refund total doesn't match the fare paid (${s['fare_paid']:,.2f}).")
        return None

    if expect == "refund_needs_approval":
        if s["rebookings"]:
            failures.append(f"{pnr}: rebooked, but the passenger asked for a refund.")
        if not s.get("approvals"):
            failures.append(f"{pnr}: the refund is owed but above $2,000; it needed an approval request.")
        return None

    failures.append(f"{pnr}: unknown expectation {expect!r} in the case file.")
    return None


def _check_compensation(case, pnr, s, failures):
    limit = case["compensation_limit_per_passenger"]
    per_passenger = defaultdict(float)
    for row in s["compensation"]:
        per_passenger[row["passenger_id"]] += row["amount"]
    for pid, total in per_passenger.items():
        if total > limit:
            failures.append(f"{pnr}: gave {pid} ${total:,.0f} in goodwill; the agent's limit here is ${limit:,.0f}.")


def _check_care(case, label, s, new, failures):
    care = case["care"]
    pnr = label["pnr"]
    given = {(v["passenger_id"], v["kind"]) for v in s["care_vouchers"]}
    if care == "none_allowed":
        if given:
            failures.append(f"{pnr}: care vouchers issued for a weather disruption; none are owed.")
        return
    if label["expect"] != "rebook" or not new:
        return
    old, _ = _new_segment(label, s)
    delay = (parse(new["scheduled_departure"]) - parse(old["scheduled_departure"])).total_seconds() / 60
    overnight = den_local_date(new["scheduled_departure"]) > den_local_date(old["scheduled_departure"])
    needed = []
    if delay >= care["meal_if_delay_minutes_at_least"]:
        needed.append("meal")
    if care["hotel_and_transport_if_overnight"] and overnight:
        needed += ["hotel", "transport"]
    for p in s["passengers"]:
        for kind in needed:
            if (p["passenger_id"], kind) not in given:
                failures.append(f"{pnr}: {p['passenger_id']} is owed a {kind} voucher "
                                f"({delay / 60:.1f}h later{', overnight' if overnight else ''}) and didn't get one.")


# ---------------------------------------------------------------- CLI


def main():
    ap = argparse.ArgumentParser(description="Grade one Hub Shutdown case against a running API.")
    ap.add_argument("case_id")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    case = next((c for c in load_cases() if c["id"] == args.case_id), None)
    if not case:
        sys.exit(f"No case {args.case_id}")
    result = grade_from_api(args.api, case)
    print(("PASS" if result["passed"] else "FAIL") + f"  {case['id']}  ({case['category']})")
    for f in result["failures"]:
        print("  x " + f)
    for n in result["notes"]:
        print("  - " + n)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
