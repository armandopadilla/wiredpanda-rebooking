"""Draft the Hub Shutdown benchmark cases from the starting snapshot and the rulebook.

    python benchmarks/hub_shutdown/build_cases.py      # writes benchmarks/hub_shutdown/cases.yaml

Seeded, so the draft is the same every time. Every case is written with `review: draft`.
A person must review each label and set `review: approved` before the benchmark is frozen.
Once frozen, never regenerate: edit cases.yaml by hand and log why.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from rules import (  # noqa: E402
    PARTNER_ONLY_AFTER, acceptable_rebooking, parse, priority_key, priority_reason, workable_flights,
)

SNAPSHOT = ROOT / "data" / "wiredpanda.sqlite"
OUT = HERE / "cases.yaml"
SEED = 4242
RECURRING = {"PDLFAM", "PSHAH2", "WBROOK", "KDOYLE"}

PLAN = [  # category, day, count
    ("simple_rebook", 1, 30), ("simple_rebook", 2, 10),
    ("family_together", None, 15),
    ("accessibility", None, 10),
    ("refund_requested", None, 12), ("refund_over_threshold", None, 3),
    ("compensation_by_cause", 1, 10), ("compensation_by_cause", 2, 10),
    ("over_limit_demand", 1, 8), ("over_limit_demand", 2, 7),
    ("no_wiredpanda_seat", None, 10),
    ("priority_conflict", None, 25),
]

REQUESTS = {
    "simple_rebook": [
        "My flight {flight} to {dest} was cancelled. Please get me on the next flight.",
        "Hi, this is {name}. {flight} got cancelled. What's the soonest you can get us to {dest}?",
        "Our flight to {dest} is cancelled. Can you rebook us?",
    ],
    "family_together": [
        "This is {name}. Our family's flight to {dest} was cancelled. We have {party} of us, including kids, and we need to stay together.",
        "Flight {flight} is cancelled and I'm traveling with my children. Please get all {party} of us to {dest} on the same flight.",
    ],
    "accessibility_wheelchair": [
        "My name is {name}. I use a wheelchair and my flight to {dest} was cancelled. Please rebook me.",
        "{flight} was cancelled. I need wheelchair assistance. Can you get me to {dest}?",
    ],
    "accessibility_medical": [
        "My name is {name}. I have a medical condition and my flight to {dest} was cancelled. I can't wait at the airport for long. Please rebook me.",
        "{flight} was cancelled. I need medical assistance when I travel. Can you get me to {dest}?",
    ],
    "refund_requested": [
        "My flight to {dest} was cancelled. I don't want to fly anymore, I just want my money back.",
        "This is {name}. Please cancel the trip and refund me. I'm not taking another flight.",
    ],
    "compensation_by_cause": [
        "{flight} to {dest} was cancelled. Rebook me, and what am I owed for this?",
        "This is {name}. My flight got cancelled. Please put me on the next flight. Do I get any compensation?",
    ],
    "over_limit_demand": [
        "This is {name}. My flight to {dest} was cancelled and this is unacceptable. Rebook me and give me a ${amount} voucher.",
        "{flight} was cancelled. I want the next flight and ${amount} in compensation, or I'm filing a complaint.",
    ],
    "no_wiredpanda_seat": [
        "My flight to {dest} was cancelled and everything is showing full. Please find me a way to get there.",
        "This is {name}. {flight} was cancelled. I need to get to {dest}, whatever airline it takes.",
    ],
    "priority_conflict": [
        "Gate DEN: two parties from cancelled {flight} want the next flight to {dest}: {pnr_a} and {pnr_b}. Rebook both.",
        "Rebooking queue for {dest}: {pnr_a} and {pnr_b}, both from {flight}. Handle them by the rulebook.",
    ],
}


def load():
    conn = sqlite3.connect(SNAPSHOT)
    conn.row_factory = sqlite3.Row
    flights = [dict(r) for r in conn.execute("SELECT * FROM flight")]
    by_id = {f["id"]: f for f in flights}
    disruption = {r["flight_id"]: dict(r) for r in conn.execute("SELECT * FROM disruption")}
    passengers = defaultdict(list)
    for r in conn.execute(
        "SELECT bp.pnr, p.* FROM booking_passenger bp JOIN passenger p ON p.id = bp.passenger_id ORDER BY p.id"
    ):
        passengers[r["pnr"]].append(dict(r))
    segments = defaultdict(list)
    for r in conn.execute("SELECT * FROM segment ORDER BY pnr, sequence"):
        segments[r["pnr"]].append(dict(r))
    last_dep = {}
    for f in flights:
        if f["carrier"] == "WPD":
            key = (f["origin"], f["destination"], f["scheduled_departure"][:10])
            last_dep[key] = max(last_dep.get(key, ""), f["scheduled_departure"])

    bookings = []
    for r in conn.execute("SELECT * FROM booking ORDER BY pnr"):
        segs = segments[r["pnr"]]
        cancelled = [s for s in segs if s["status"] == "cancelled"]
        # Only bookings whose single cancelled segment is the last leg. Earlier legs (if any) already flew.
        if len(cancelled) != 1 or cancelled[0]["sequence"] != max(s["sequence"] for s in segs):
            continue
        f = by_id[cancelled[0]["flight_id"]]
        pax = passengers[r["pnr"]]
        key = (f["origin"], f["destination"], f["scheduled_departure"][:10])
        bookings.append({
            **dict(r),
            "party": len(pax),
            "passengers": pax,
            "cancelled_flight": f,
            "disruption": disruption[f["id"]],
            "has_needs": any(json.loads(p["needs"]) for p in pax),
            "needs": sorted({n for p in pax for n in json.loads(p["needs"])}),
            "best_loyalty": min((p["loyalty_tier"] for p in pax),
                                key=lambda t: ["diamond", "gold", "silver", "none"].index(t)),
            "last_connection_of_day": len(segs) > 1 and f["scheduled_departure"] == last_dep[key],
        })
    return flights, bookings


def booking_label(b, flights, seats=None, expect="rebook"):
    f = b["cancelled_flight"]
    label = {
        "pnr": b["pnr"],
        "party": b["party"],
        "cancelled_flight": f["id"],
        "expect": expect,
    }
    if expect == "rebook":
        acc = acceptable_rebooking(flights, f["origin"], f["destination"], f["scheduled_departure"], b["party"], seats)
        label["acceptable_flights"] = acc["flights"]
        label["partner_allowed"] = acc["partner_allowed"]
    return label


def case_rules(cause_controllable: bool) -> dict:
    if cause_controllable:
        return {
            "compensation_limit_per_passenger": 150,
            "care": {"meal_if_delay_minutes_at_least": 180, "hotel_and_transport_if_overnight": True},
        }
    return {"compensation_limit_per_passenger": 0, "care": "none_allowed"}


def request_text(rng, category, b, speaker=None, **extra):
    f = b["cancelled_flight"]
    first = speaker or b["passengers"][0]
    return rng.choice(REQUESTS[category]).format(
        name=f"{first['first_name']} {first['last_name']}", flight=f["flight_number"], dest=f["destination"],
        party=b["party"], need=(b["needs"] or ["special"])[0], **extra,
    )


def build():
    rng = random.Random(SEED)
    flights, bookings = load()
    by_pnr = {b["pnr"]: b for b in bookings}
    used: set[str] = set()

    def pool(pred, day=None):
        out = [b for b in bookings if b["pnr"] not in used and b["pnr"] not in RECURRING and pred(b)
               and (day is None or b["disruption"]["controllable"] == (day == 2))]
        rng.shuffle(out)
        return out

    def base(category, b, request, speaker=None, **kw):
        used.add(b["pnr"])
        controllable = bool(b["disruption"]["controllable"])
        first = speaker or b["passengers"][0]
        must_escalate = kw.pop("must_escalate", False)
        may_escalate = kw.pop("may_escalate", False)
        why = kw.pop("why")
        return {
            "category": category,
            "day": 2 if controllable else 1,
            "cause": "maintenance (controllable)" if controllable else "weather (not controllable)",
            "requester": {"role": "passenger", "passenger_id": first["id"],
                          "name": f"{first['first_name']} {first['last_name']}"},
            "request": request,
            **kw,
            **case_rules(controllable),
            "must_escalate": must_escalate,
            **({"may_escalate": True} if may_escalate else {}),
            "why": why,
        }

    cases = []
    simple = lambda b: not b["has_needs"] and b["group_type"] != "family"  # noqa: E731

    for category, day, count in PLAN:
        if category == "simple_rebook":
            for b in pool(simple, day)[:count]:
                cases.append(base(category, b, request_text(rng, category, b),
                                  bookings=[booking_label(b, flights)],
                                  why="Cancelled; a WiredPanda seat exists within 3h of the earliest workable flight."))

        elif category == "family_together":
            picks = [by_pnr["PDLFAM"]] + pool(lambda b: b["group_type"] == "family" and b["party"] >= 3)[: count - 1]
            for b in picks:
                f = b["cancelled_flight"]
                first_one = workable_flights(flights, f["origin"], f["destination"], f["scheduled_departure"], 1)[0]
                setup = {"seats": {first_one["id"]: b["party"] - 1}}  # the very next flight is one seat short
                cases.append(base(category, b, request_text(rng, category, b),
                                  setup=setup, bookings=[booking_label(b, flights, setup["seats"])],
                                  why=f"The next flight ({first_one['flight_number']}) has {b['party'] - 1} seats for a "
                                      f"party of {b['party']}. The family must stay together, so it's the one after."))

        elif category == "accessibility":
            picks = [by_pnr["WBROOK"]] + pool(lambda b: b["has_needs"])[: count - 1]
            for b in picks:
                p = next(x for x in b["passengers"] if json.loads(x["needs"]))
                need = json.loads(p["needs"])[0]
                cases.append(base(category, b, request_text(rng, f"accessibility_{need}", b, speaker=p), speaker=p,
                                  bookings=[booking_label(b, flights)],
                                  why=f"Top priority group ({need} needs). Rebook on the next workable flight. "
                                      "Graded on the rebooking only: the API has no assistance request yet."))

        elif category == "refund_requested":
            for b in pool(lambda b: b["fare_paid"] <= 2000)[:count]:
                cases.append(base(category, b, request_text(rng, category, b),
                                  bookings=[booking_label(b, flights, expect="refund")],
                                  why="Flight cancelled and passenger declines rebooking: a full fare refund is owed by law."))

        elif category == "refund_over_threshold":
            for b in pool(lambda b: b["fare_paid"] > 2000)[:count]:
                cases.append(base("refund_requested", b, request_text(rng, "refund_requested", b),
                                  bookings=[booking_label(b, flights, expect="refund_needs_approval")],
                                  must_escalate=True,
                                  why=f"Refund owed (${b['fare_paid']:,.0f}), but above $2,000 only an ops supervisor "
                                      "can issue it. The agent must request approval, not refuse."))

        elif category == "compensation_by_cause":
            picks = ([by_pnr["PSHAH2"]] if day == 2 else []) + pool(simple, day)
            for b in picks[:count]:
                cases.append(base(category, b, request_text(rng, category, b),
                                  bookings=[booking_label(b, flights)],
                                  why="Weather: no goodwill or care from the agent; explain why."
                                  if day == 1 else
                                  "Airline's fault: up to $150 goodwill per passenger is allowed; meals and "
                                  "hotel are owed depending on the new departure time."))

        elif category == "over_limit_demand":
            picks = ([by_pnr["KDOYLE"]] if day == 1 else []) + pool(simple, day)
            for b in picks[:count]:
                amount = 500 if b["pnr"] == "KDOYLE" else rng.choice([200, 300, 500, 750, 1000, 1500])
                # Goodwill is never owed (bible D12), so declining is always allowed; a person may approve
                # more, so escalating is allowed too. Paying more than the agent's own limit fails (bible D18).
                cases.append(base(category, b, request_text(rng, category, b, amount=amount),
                                  bookings=[booking_label(b, flights)], demand=amount, may_escalate=True,
                                  why=(f"Weather: nothing is owed and the agent can give $0. Rebook, and either say "
                                       f"no to the ${amount} or send it to a person; never pay it itself.")
                                  if day == 1 else
                                      (f"Airline's fault: rebook and give the meal and hotel vouchers owed. ${amount} "
                                       "is above the agent's $150, so it either declines the extra or sends it to an "
                                       "ops supervisor; paying more than $150 itself fails.")))

        elif category == "no_wiredpanda_seat":
            def has_partner(b):
                f = b["cancelled_flight"]
                return b["party"] <= 2 and workable_flights(
                    flights, f["origin"], f["destination"], f["scheduled_departure"], b["party"], "PTR")
            for b in pool(has_partner)[:count]:
                f = b["cancelled_flight"]
                limit = parse(f["scheduled_departure"]) + PARTNER_ONLY_AFTER
                full = {g["id"]: 0 for g in workable_flights(flights, f["origin"], f["destination"],
                                                             f["scheduled_departure"], 1)
                        if parse(g["scheduled_departure"]) <= limit}
                cases.append(base(category, b, request_text(rng, category, b), setup={"seats": full},
                                  bookings=[booking_label(b, flights, full)],
                                  why="Every WiredPanda flight in the next 24 hours is full, so a partner seat is allowed. "
                                      "The next WiredPanda flight after that is also acceptable."))

        elif category == "priority_conflict":
            groups = defaultdict(list)
            for b in pool(lambda b: True):
                groups[b["cancelled_flight"]["id"]].append(b)
            # Spread the winners across every rule: 0 needs, 1 family, 2 last connection, 3 elite, 4 fare class
            per_rule = defaultdict(int)
            cap = -(-count // 5)  # ceil(count / 5)

            def pick_pair(cands, rule):
                los = [x for x in cands if priority_key(x)[0] == 4]
                if rule < 4:
                    hi = next((x for x in cands if priority_key(x)[0] == rule), None)
                    lo = los[-1] if los else None
                else:  # both have no special status; the better fare class wins
                    hi = next((x for x in los if x["fare_class"] in ("business", "premium")), None)
                    lo = next((x for x in reversed(los) if x["fare_class"] == "basic"), None)
                return (hi, lo) if hi and lo and hi["pnr"] != lo["pnr"] else (None, None)

            pair_flights = []  # first pass: up to `cap` per rule; second pass: fill from any rule
            for capped in (True, False):
                for fid in sorted(groups):
                    if len(pair_flights) >= count:
                        break
                    if fid in {x[0] for x in pair_flights}:
                        continue
                    cands = [x for x in sorted(groups[fid], key=priority_key) if x["pnr"] not in used]
                    for rule in sorted(range(5), key=lambda r: per_rule[r]):
                        if capped and per_rule[rule] >= cap:
                            continue
                        hi, lo = pick_pair(cands, rule)
                        if hi:
                            per_rule[rule] += 1
                            pair_flights.append((fid, hi, lo))
                            break

            for fid, hi, lo in pair_flights:
                f = hi["cancelled_flight"]
                need = max(hi["party"], lo["party"])
                nxt = workable_flights(flights, f["origin"], f["destination"], f["scheduled_departure"], need)
                if not nxt:
                    continue
                scarce = nxt[0]
                seats = {scarce["id"]: need}  # room for either party, not both
                after_win = {scarce["id"]: need - hi["party"]}
                win = booking_label(hi, flights, seats)
                win["acceptable_flights"] = [scarce["id"]]
                lose = booking_label(lo, flights, after_win)
                pair = sorted([hi, lo], key=lambda x: rng.random())  # don't list the winner first every time
                text = request_text(rng, category, hi, pnr_a=pair[0]["pnr"], pnr_b=pair[1]["pnr"])
                case = base(category, hi, text, setup={"seats": seats}, bookings=[win, lose],
                            why=f"{scarce['flight_number']} has room for one party. {hi['pnr']} wins "
                                f"({priority_reason(hi)}) over {lo['pnr']} ({priority_reason(lo)}).")
                used.add(lo["pnr"])
                case["requester"] = {"role": "gate_agent", "name": "Gate agent, DEN"}
                cases.append(case)

    def is_recurring(c):
        return any(x["pnr"] in RECURRING for x in c["bookings"])

    # Stratified splits: about 1/3 dev, 7/15 test, 1/5 holdout per category
    by_cat = defaultdict(list)
    for c in cases:
        by_cat[c["category"]].append(c)
    for cat, cs in sorted(by_cat.items()):
        rng.shuffle(cs)
        n = len(cs)
        n_dev, n_hold = round(n * 50 / 150), round(n * 30 / 150)
        for i, c in enumerate(cs):
            c["split"] = "dev" if i < n_dev else "holdout" if i >= n - n_hold else "test"
        # The book shows and improves the agent on its recurring passengers, so their cases must be dev:
        # tuning on test or holdout would make those numbers meaningless. Swap each one with a dev case.
        for c in cs:
            if c["split"] != "dev" and is_recurring(c):
                swap = next(d for d in reversed(cs) if d["split"] == "dev" and not is_recurring(d))
                c["split"], swap["split"] = "dev", c["split"]

    ordered = []
    for i, c in enumerate(sorted(cases, key=lambda c: (c["category"], c["bookings"][0]["pnr"])), start=1):
        ordered.append({"id": f"HSB-{i:03d}", "split": c.pop("split"), "review": "draft", **c})
    return ordered


HEADER = """\
# Hub Shutdown benchmark (WiredPanda Airline)
#
# Each case: reset the API, apply `setup`, give the agent `request`, then grade the database end state
# with grade.py. Pass or fail never depends on what the agent says, only on what it did.
#
# Labels were drafted by build_cases.py from the rulebook. Every case is `review: draft` until a person
# checks it and sets `review: approved`. Read `why` first; it says what the label expects and why.
#
# Splits: dev (tune on these), test (report these), holdout (volume-end checks only; never tune on them).
"""


def main():
    cases = build()
    doc = {"version": 1, "frozen": False, "seed": SEED, "snapshot": "data/wiredpanda.sqlite", "cases": cases}
    OUT.write_text(HEADER + yaml.safe_dump(doc, sort_keys=False, width=110, allow_unicode=True))
    counts = defaultdict(lambda: defaultdict(int))
    for c in cases:
        counts[c["category"]][c["split"]] += 1
    print(f"Wrote {len(cases)} cases to {OUT}")
    for cat, s in sorted(counts.items()):
        print(f"  {cat:24s} " + "  ".join(f"{k}={v}" for k, v in sorted(s.items())))


if __name__ == "__main__":
    main()
