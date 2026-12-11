"""Generate the WiredPanda Airline starting snapshot (data/wiredpanda.sqlite).

Seeded, so every reader gets exactly the same flights, passengers and bookings.

    python data/generate.py              # writes data/wiredpanda.sqlite
    python data/generate.py --out x.db   # somewhere else

The story (BOOK_BIBLE.md section 5):
  Day 1, Fri 2027-01-15: a blizzard closes DEN 10:00-16:00 local. Weather: not controllable.
  Day 2, Sat 2027-01-16: a maintenance problem grounds 10 aircraft. Controllable.
  Day 3, Sun 2027-01-17: a normal day, so there are seats to rebook onto.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airline.db import create_schema  # noqa: E402

SEED = 2027
DAYS = [datetime(2027, 1, 15), datetime(2027, 1, 16), datetime(2027, 1, 17)]
DEN_UTC_OFFSET = timedelta(hours=7)  # Denver is UTC-7 in January (MST)
CLOSURE_LOCAL = (10 * 60, 16 * 60)  # minutes after local midnight, Day 1
GROUNDED_TAILS = 10  # Day 2
LOAD_FACTOR = 0.82
CONNECTION_SHARE = 0.30
PARTNER_SEATS_PER_FLIGHT = 8

AIRPORTS = {  # code: (name, timezone, block minutes from/to DEN)
    "DEN": ("Denver International", "America/Denver", 0),
    "ORD": ("Chicago O'Hare", "America/Chicago", 150),
    "LAX": ("Los Angeles International", "America/Los_Angeles", 150),
    "SFO": ("San Francisco International", "America/Los_Angeles", 165),
    "SEA": ("Seattle-Tacoma International", "America/Los_Angeles", 165),
    "PHX": ("Phoenix Sky Harbor", "America/Phoenix", 110),
    "DFW": ("Dallas/Fort Worth International", "America/Chicago", 120),
    "IAH": ("Houston George Bush Intercontinental", "America/Chicago", 150),
    "ATL": ("Atlanta Hartsfield-Jackson", "America/New_York", 180),
    "JFK": ("New York John F. Kennedy", "America/New_York", 230),
    "BOS": ("Boston Logan", "America/New_York", 240),
    "MSP": ("Minneapolis-St Paul", "America/Chicago", 115),
    "SLC": ("Salt Lake City International", "America/Denver", 90),
    "LAS": ("Las Vegas Harry Reid", "America/Los_Angeles", 115),
    "MCO": ("Orlando International", "America/New_York", 230),
}
SPOKES = [c for c in AIRPORTS if c != "DEN"]

AIRCRAFT_TYPES = [("E175", 76), ("A220", 130), ("A320", 150), ("B737-8", 166)]

# Local DEN clock, minutes after midnight. Each tail flies one out-and-back pair a day.
# (outbound DEN departure, inbound DEN arrival)
PAIRS = [(7 * 60, 12 * 60 + 30), (11 * 60, 16 * 60 + 30), (15 * 60, 20 * 60 + 30), (19 * 60, 8 * 60 + 30)]

FIRST_NAMES = [
    "James", "Maria", "Wei", "Aisha", "Daniel", "Sofia", "Michael", "Fatima", "David", "Mei",
    "Carlos", "Emily", "Ahmed", "Olivia", "Hiroshi", "Grace", "Luis", "Hannah", "Omar", "Chloe",
    "Ethan", "Priya", "Noah", "Ana", "Samuel", "Leah", "Ivan", "Nora", "Kofi", "Zoe",
    "Mateo", "Ruth", "Arjun", "Lucy", "Tomas", "Amara", "Ben", "Yuki", "Jonah", "Elena",
]
LAST_NAMES = [
    "Smith", "Garcia", "Chen", "Johnson", "Nguyen", "Williams", "Patel", "Brown", "Kim", "Lopez",
    "Miller", "Okafor", "Davis", "Hernandez", "Wilson", "Singh", "Anderson", "Martinez", "Taylor", "Ito",
    "Thomas", "Rossi", "Moore", "Cohen", "Jackson", "Silva", "White", "Haddad", "Harris", "Novak",
]

FARES = [  # class, share, per-person fare range (USD)
    ("basic", 0.60, (89, 189)),
    ("main", 0.25, (149, 349)),
    ("premium", 0.10, (299, 599)),
    ("business", 0.05, (599, 1299)),
]
TIERS = [("none", 0.70), ("silver", 0.20), ("gold", 0.07), ("diamond", 0.03)]
NEEDS_SHARE = 0.03

PNR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no I, O, 0, 1


def utc(day: datetime, local_minutes: int) -> datetime:
    return (day + timedelta(minutes=local_minutes) + DEN_UTC_OFFSET).replace(tzinfo=timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def weighted(rng: random.Random, items):
    r, acc = rng.random(), 0.0
    for value, share, *rest in items:
        acc += share
        if r < acc:
            return (value, *rest) if rest else value
    last = items[-1]
    return (last[0], *last[2:]) if len(last) > 2 else last[0]


class Builder:
    def __init__(self, conn: sqlite3.Connection, seed: int = SEED):
        self.conn = conn
        self.rng = random.Random(seed)
        self.flights: dict[str, dict] = {}
        self.pnrs: set[str] = set()
        self.passenger_count = 0

    # ---------- network ----------

    def build_network(self) -> None:
        c = self.conn
        for code, (name, tz, _) in AIRPORTS.items():
            c.execute("INSERT INTO airport VALUES (?,?,?)", (code, name, tz))

        tails = []
        for i, spoke in enumerate(SPOKES):
            for p in range(len(PAIRS)):
                ac_type, seats = self.rng.choice(AIRCRAFT_TYPES)
                tail = f"N{300 + i * len(PAIRS) + p}BD"
                c.execute("INSERT INTO aircraft VALUES (?,?,?)", (tail, ac_type, seats))
                tails.append((tail, spoke, p, seats))

        jitter = {(s, p): self.rng.randint(-25, 25) for s in SPOKES for p in range(len(PAIRS))}
        number = {(s, p, d): 1000 + i * 10 + p * 2 + d for i, s in enumerate(SPOKES) for p in range(4) for d in (0, 1)}

        for day in DAYS:
            for tail, spoke, p, seats in tails:
                block = AIRPORTS[spoke][2]
                out_dep, in_arr = PAIRS[p]
                out_dep += jitter[(spoke, p)]
                in_arr += jitter[(spoke, p)]
                self._add_flight(day, f"WPD {number[(spoke, p, 0)]}", "WPD", "DEN", spoke,
                                 utc(day, out_dep), block, tail, seats)
                self._add_flight(day, f"WPD {number[(spoke, p, 1)]}", "WPD", spoke, "DEN",
                                 utc(day, in_arr - block), block, tail, seats)
            # Partner (fictional carrier PTR): one flight each way per spoke, few seats sold to WiredPanda.
            for i, spoke in enumerate(SPOKES):
                block = AIRPORTS[spoke][2]
                self._add_flight(day, f"PTR {500 + i * 2}", "PTR", "DEN", spoke, utc(day, 13 * 60 + 15),
                                 block, None, PARTNER_SEATS_PER_FLIGHT)
                self._add_flight(day, f"PTR {501 + i * 2}", "PTR", spoke, "DEN", utc(day, 9 * 60),
                                 block, None, PARTNER_SEATS_PER_FLIGHT)

    def _add_flight(self, day, number, carrier, origin, dest, dep, block, tail, capacity):
        fid = f"{number.replace(' ', '')}-{day:%Y-%m-%d}"
        arr = dep + timedelta(minutes=block)
        self.flights[fid] = {
            "id": fid, "number": number, "carrier": carrier, "origin": origin, "dest": dest,
            "dep": dep, "arr": arr, "tail": tail, "capacity": capacity, "available": capacity,
            "status": "scheduled", "day": day,
        }

    # ---------- disruptions ----------

    def apply_disruptions(self, must_ground: list[str]) -> None:
        day1, day2 = DAYS[0], DAYS[1]
        start, end = utc(day1, CLOSURE_LOCAL[0]), utc(day1, CLOSURE_LOCAL[1])
        announced1 = iso(utc(day1, 6 * 60))
        for f in self.flights.values():
            touches_den = (f["origin"] == "DEN" and start <= f["dep"] < end) or (
                f["dest"] == "DEN" and start <= f["arr"] < end
            )
            if f["day"] == day1 and touches_den:
                self._cancel(f, "weather", False, announced1)

        day2_tails = sorted({f["tail"] for f in self.flights.values() if f["tail"] and f["day"] == day2})
        pool = [t for t in day2_tails if t not in must_ground]
        grounded = list(must_ground) + self.rng.sample(pool, GROUNDED_TAILS - len(must_ground))
        announced2 = iso(utc(day2, 5 * 60))
        for f in self.flights.values():
            if f["day"] == day2 and f["tail"] in grounded:
                self._cancel(f, "maintenance", True, announced2)

    def _cancel(self, f, cause, controllable, announced):
        f["status"] = "cancelled"
        f["disruption"] = (cause, controllable, announced)

    # ---------- people and bookings ----------

    def _pnr(self) -> str:
        while True:
            p = "".join(self.rng.choice(PNR_ALPHABET) for _ in range(6))
            if p not in self.pnrs:
                self.pnrs.add(p)
                return p

    def _passenger(self, first=None, last=None, child=False, tier=None, needs=None) -> str:
        self.passenger_count += 1
        pid = f"P{self.passenger_count:06d}"
        first = first or self.rng.choice(FIRST_NAMES)
        last = last or self.rng.choice(LAST_NAMES)
        tier = tier or ("none" if child else weighted(self.rng, TIERS))
        if needs is None:
            needs = [self.rng.choice(["wheelchair", "medical"])] if self.rng.random() < NEEDS_SHARE else []
        email = f"{first}.{last}.{pid}@example.com".lower()
        self.conn.execute(
            "INSERT INTO passenger VALUES (?,?,?,?,?,?,?)",
            (pid, first, last, int(child), tier, json.dumps(needs), email),
        )
        return pid

    def _booking(self, flights: list[dict], party: list[str], group_type: str, has_children: bool,
                 fare_class: str | None = None, per_person: float | None = None, pnr: str | None = None,
                 booked_at: datetime | None = None) -> str:
        if fare_class is None:
            fare_class, (lo, hi) = weighted(self.rng, FARES)
            per_person = self.rng.randint(lo, hi)
        if len(flights) > 1:
            per_person = round(per_person * 1.5)
        pnr = pnr or self._pnr()
        self.pnrs.add(pnr)
        booked_at = booked_at or datetime(2026, 10, 1, tzinfo=timezone.utc) + timedelta(
            minutes=self.rng.randint(0, 101 * 24 * 60)
        )
        self.conn.execute(
            "INSERT INTO booking (pnr, booked_at, fare_class, fare_paid, group_type, has_children) VALUES (?,?,?,?,?,?)",
            (pnr, iso(booked_at), fare_class, float(per_person * len(party)), group_type, int(has_children)),
        )
        for pid in party:
            self.conn.execute("INSERT INTO booking_passenger VALUES (?,?)", (pnr, pid))
        for seq, f in enumerate(flights, start=1):
            status = "cancelled" if f["status"] == "cancelled" else "confirmed"
            self.conn.execute(
                "INSERT INTO segment (pnr, flight_id, sequence, status) VALUES (?,?,?,?)",
                (pnr, f["id"], seq, status),
            )
            f["available"] -= len(party)
        return pnr

    def find(self, origin, dest, day, carrier="WPD", pair=None):
        cands = sorted(
            (x for x in self.flights.values() if x["origin"] == origin and x["dest"] == dest
             and x["carrier"] == carrier and x["day"].strftime("%Y-%m-%d") == day),
            key=lambda x: x["dep"],
        )
        return cands[pair] if pair is not None else cands

    def priya_flight(self) -> dict:
        """Priya's Day 2 DEN -> JFK flight. Its aircraft is always one of the grounded ones."""
        return self.find("DEN", "JFK", "2027-01-16", pair=1)

    def add_recurring_passengers(self) -> None:
        """The four people every chapter uses (bible section 5), with fixed PNRs."""
        find = self.find
        day1 = "2027-01-15"

        # Padilla family: SEA -> DEN (lands 08:30, before the storm) -> MCO (11:00, cancelled)
        padilla = [
            self._passenger("Marco", "Padilla", tier="none", needs=[]),
            self._passenger("Elena", "Padilla", tier="none", needs=[]),
            self._passenger("Sofia", "Padilla", child=True, needs=[]),
            self._passenger("Diego", "Padilla", child=True, needs=[]),
        ]
        sea_den = [x for x in find("SEA", "DEN", day1) if x["arr"] < utc(DAYS[0], CLOSURE_LOCAL[0])][0]
        den_mco = [x for x in find("DEN", "MCO", day1) if x["dep"] > sea_den["arr"] + timedelta(minutes=45)][0]
        self._booking([sea_den, den_mco], padilla, "family", True, "main", 219, pnr="PDLFAM",
                      booked_at=datetime(2026, 11, 2, 18, 40, tzinfo=timezone.utc))

        # Priya Shah: diamond tier, DEN -> JFK on Day 2, on an aircraft that gets grounded (controllable)
        priya = self._passenger("Priya", "Shah", tier="diamond", needs=[])
        den_jfk = self.priya_flight()
        self._booking([den_jfk], [priya], "solo", False, "business", 1049, pnr="PSHAH2",
                      booked_at=datetime(2026, 12, 1, 15, 5, tzinfo=timezone.utc))

        # Walter Brooks: needs wheelchair assistance, DEN -> PHX at 11:00 on Day 1 (cancelled, weather)
        walter = self._passenger("Walter", "Brooks", tier="silver", needs=["wheelchair"])
        den_phx = find("DEN", "PHX", day1, pair=1)
        self._booking([den_phx], [walter], "solo", False, "main", 189, pnr="WBROOK",
                      booked_at=datetime(2026, 10, 20, 9, 30, tzinfo=timezone.utc))

        # Kevin Doyle: DEN -> ORD at 15:00 on Day 1 (cancelled, weather). Will demand $500 goodwill.
        kevin = self._passenger("Kevin", "Doyle", tier="none", needs=[])
        den_ord = find("DEN", "ORD", day1, pair=2)
        self._booking([den_ord], [kevin], "solo", False, "main", 249, pnr="KDOYLE",
                      booked_at=datetime(2026, 12, 15, 22, 10, tzinfo=timezone.utc))

    def fill_bookings(self) -> None:
        wpd = [x for x in self.flights.values() if x["carrier"] == "WPD"]
        target = {x["id"]: int(x["capacity"] * (1 - LOAD_FACTOR)) for x in wpd}  # seats left unsold

        def room(x, n):
            return x["available"] - n >= target[x["id"]]

        inbound = sorted((x for x in wpd if x["dest"] == "DEN"), key=lambda x: x["arr"])
        outbound = sorted((x for x in wpd if x["origin"] == "DEN"), key=lambda x: x["dep"])
        total_seats = sum(x["capacity"] for x in wpd)

        # Connections first: X -> DEN -> Y, 45 to 180 minutes at DEN
        conn_target = int(total_seats * LOAD_FACTOR * CONNECTION_SHARE / 2)
        filled, attempts = 0, 0
        while filled < conn_target and attempts < conn_target * 20:
            attempts += 1
            a = self.rng.choice(inbound)
            options = [
                b for b in outbound
                if b["dest"] != a["origin"]
                and timedelta(minutes=45) <= b["dep"] - a["arr"] <= timedelta(minutes=180)
            ]
            if not options:
                continue
            b = self.rng.choice(options)
            kind, party, kids = self._random_party_sized(min(a["available"] - target[a["id"]],
                                                          b["available"] - target[b["id"]]))
            if not party:
                continue
            self._booking([a, b], party, kind, kids)
            filled += len(party)

        # Then direct bookings until every flight reaches the load factor
        for x in sorted(wpd, key=lambda x: x["id"]):
            while room(x, 1):
                kind, party, kids = self._random_party_sized(x["available"] - target[x["id"]])
                if not party:
                    break
                self._booking([x], party, kind, kids)

    def _random_party_sized(self, max_size: int):
        if max_size <= 0:
            return None, [], False
        for _ in range(5):
            kind = weighted(self.rng, [("solo", 0.60), ("group", 0.25), ("family", 0.15)])
            size = {"solo": 1, "group": self.rng.randint(2, 3), "family": self.rng.randint(3, 5)}[kind]
            if size <= max_size:
                break
        else:
            kind, size = "solo", 1
        last = self.rng.choice(LAST_NAMES)
        if kind == "solo":
            return kind, [self._passenger()], False
        if kind == "group":
            return kind, [self._passenger() for _ in range(size)], False
        adults = [self._passenger(last=last) for _ in range(2)]
        kids = [self._passenger(last=last, child=True, needs=[]) for _ in range(size - 2)]
        return kind, adults + kids, True

    # ---------- write ----------

    def write_flights(self) -> None:
        for x in sorted(self.flights.values(), key=lambda x: x["id"]):
            self.conn.execute(
                "INSERT INTO flight VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (x["id"], x["number"], x["carrier"], x["origin"], x["dest"], iso(x["dep"]), iso(x["arr"]),
                 x["tail"], x["capacity"], max(x["available"], 0), x["status"]),
            )
            if "disruption" in x:
                cause, controllable, announced = x["disruption"]
                self.conn.execute(
                    "INSERT INTO disruption VALUES (?,?,?,?,?)", (x["id"], cause, int(controllable), announced, None)
                )


def generate(out: Path, seed: int = SEED) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    conn = sqlite3.connect(tmp)
    create_schema(conn)
    conn.execute("BEGIN")
    b = Builder(conn, seed)
    b.build_network()
    b.apply_disruptions(must_ground=[b.priya_flight()["tail"]])
    b.add_recurring_passengers()  # before random bookings, so their flights have room
    b.fill_bookings()
    b.write_flights()
    conn.execute("COMMIT")
    summary = summarize(conn)
    conn.execute("VACUUM")
    conn.close()
    tmp.replace(out)
    return summary


def summarize(conn: sqlite3.Connection) -> dict:
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    affected = """
        SELECT COUNT(DISTINCT bp.passenger_id) FROM booking_passenger bp
        JOIN segment s ON s.pnr = bp.pnr JOIN disruption d ON d.flight_id = s.flight_id
        WHERE d.cause = '{}'"""
    return {
        "wiredpanda_flights": q("SELECT COUNT(*) FROM flight WHERE carrier = 'WPD'"),
        "partner_flights": q("SELECT COUNT(*) FROM flight WHERE carrier = 'PTR'"),
        "cancelled_day1_weather": q("SELECT COUNT(*) FROM disruption WHERE cause = 'weather'"),
        "cancelled_day2_maintenance": q("SELECT COUNT(*) FROM disruption WHERE cause = 'maintenance'"),
        "passengers": q("SELECT COUNT(*) FROM passenger"),
        "bookings": q("SELECT COUNT(*) FROM booking"),
        "affected_passengers_day1": q(affected.format("weather")),
        "affected_passengers_day2": q(affected.format("maintenance")),
        "seats_left_on_flights_not_cancelled": q(
            "SELECT COALESCE(SUM(seats_available), 0) FROM flight WHERE status != 'cancelled' AND carrier = 'WPD'"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "wiredpanda.sqlite")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    summary = generate(args.out, args.seed)
    print(f"Wrote {args.out}")
    for k, v in summary.items():
        print(f"  {k:40s} {v:>7,}")


if __name__ == "__main__":
    main()
