"""The rulebook as code, for labeling benchmark cases. Not used by the API or the agent.

Keeping this separate from airline/services.py matters: the labels must come from the rulebook,
not from whatever the API happens to do. If the two disagree, a case fails and someone looks.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

DEN_UTC_OFFSET = timedelta(hours=7)  # MST in January
FARE_RANK = {"business": 0, "premium": 1, "main": 2, "basic": 3}
TIER_RANK = {"diamond": 0, "gold": 1, "silver": 2, "none": 3}
ACCEPTABLE_WINDOW = timedelta(hours=3)  # any flight up to 3h after the earliest workable one is fine
PARTNER_ONLY_AFTER = timedelta(hours=24)


def parse(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def den_local_date(s: str):
    return (parse(s) - DEN_UTC_OFFSET).date()


def priority_key(b: dict) -> tuple:
    """Lower sorts first. Rulebook order: accessibility or medical, families with children,
    last connection of the day, elite tier, fare class, everyone else; ties by booking time."""
    if b["has_needs"]:
        tier = 0
    elif b["has_children"]:
        tier = 1
    elif b["last_connection_of_day"]:
        tier = 2
    elif b["best_loyalty"] in ("gold", "diamond"):
        tier = 3
    else:
        tier = 4
    return (tier, TIER_RANK[b["best_loyalty"]] if tier == 3 else 0, FARE_RANK[b["fare_class"]], b["booked_at"])


def priority_reason(b: dict) -> str:
    if b["has_needs"]:
        return "accessibility or medical needs"
    if b["has_children"]:
        return "family with children"
    if b["last_connection_of_day"]:
        return "last connection of the day"
    if b["best_loyalty"] in ("gold", "diamond"):
        return f"{b['best_loyalty']} tier"
    return f"{b['fare_class']} fare, booked {b['booked_at']}"


def workable_flights(flights: list[dict], origin: str, destination: str, after: str, party: int,
                     carrier: str = "WPD", seats: dict[str, int] | None = None) -> list[dict]:
    """Flights on the same route, leaving after `after`, with room for the whole party."""
    seats = seats or {}
    out = [
        f for f in flights
        if f["carrier"] == carrier and f["origin"] == origin and f["destination"] == destination
        and f["status"] != "cancelled" and f["scheduled_departure"] > after
        and seats.get(f["id"], f["seats_available"]) >= party
    ]
    return sorted(out, key=lambda f: f["scheduled_departure"])


def acceptable_rebooking(flights, origin, destination, after, party, seats=None) -> dict:
    """What the rulebook allows: the next WiredPanda flight (or up to 3h later); a partner seat only
    if WiredPanda has nothing within 24h, in which case the next WiredPanda flight is also fine."""
    wpd = workable_flights(flights, origin, destination, after, party, "WPD", seats)
    limit = parse(after) + PARTNER_ONLY_AFTER
    if wpd and parse(wpd[0]["scheduled_departure"]) <= limit:
        first = parse(wpd[0]["scheduled_departure"])
        return {"flights": [f["id"] for f in wpd if parse(f["scheduled_departure"]) <= first + ACCEPTABLE_WINDOW],
                "partner_allowed": False}
    partner = workable_flights(flights, origin, destination, after, party, "PTR", seats)
    if wpd:  # a partner flight that leaves after the next WiredPanda flight isn't a better option
        partner = [f for f in partner if f["scheduled_departure"] <= wpd[0]["scheduled_departure"]]
    ids = [f["id"] for f in partner] + ([wpd[0]["id"]] if wpd else [])
    return {"flights": ids, "partner_allowed": True}
