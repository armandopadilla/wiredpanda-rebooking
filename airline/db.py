"""SQLite storage.

Two files:
  data/wiredpanda.sqlite  the starting snapshot, made by data/generate.py and committed to git
  var/wiredpanda.db       the working copy the API changes; /admin/reset copies the snapshot over it
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(os.environ.get("WIREDPANDA_SNAPSHOT", ROOT / "data" / "wiredpanda.sqlite"))
WORKING = Path(os.environ.get("WIREDPANDA_DB", ROOT / "var" / "wiredpanda.db"))

SCHEMA = """
CREATE TABLE airport (
    code      TEXT PRIMARY KEY,
    name      TEXT NOT NULL,
    timezone  TEXT NOT NULL
);

CREATE TABLE aircraft (
    tail_number TEXT PRIMARY KEY,
    type        TEXT NOT NULL,
    seats       INTEGER NOT NULL
);

CREATE TABLE flight (
    id                  TEXT PRIMARY KEY,          -- e.g. WPD1234-2027-01-15
    flight_number       TEXT NOT NULL,             -- e.g. WPD 1234
    carrier             TEXT NOT NULL,             -- WPD or PTR (partner)
    origin              TEXT NOT NULL REFERENCES airport(code),
    destination         TEXT NOT NULL REFERENCES airport(code),
    scheduled_departure TEXT NOT NULL,             -- ISO 8601, UTC
    scheduled_arrival   TEXT NOT NULL,
    tail_number         TEXT REFERENCES aircraft(tail_number),
    capacity            INTEGER NOT NULL,
    seats_available     INTEGER NOT NULL CHECK (seats_available >= 0),
    status              TEXT NOT NULL CHECK (status IN ('scheduled','delayed','cancelled','departed'))
);
CREATE INDEX flight_route ON flight(origin, destination, scheduled_departure);

CREATE TABLE disruption (
    flight_id     TEXT PRIMARY KEY REFERENCES flight(id),
    cause         TEXT NOT NULL CHECK (cause IN ('weather','maintenance')),
    controllable  INTEGER NOT NULL,                -- 0 or 1
    announced_at  TEXT NOT NULL,
    delay_minutes INTEGER
);

CREATE TABLE passenger (
    id            TEXT PRIMARY KEY,
    first_name    TEXT NOT NULL,
    last_name     TEXT NOT NULL,
    is_child      INTEGER NOT NULL DEFAULT 0,
    loyalty_tier  TEXT NOT NULL CHECK (loyalty_tier IN ('none','silver','gold','diamond')),
    needs         TEXT NOT NULL DEFAULT '[]',      -- JSON list, e.g. ["wheelchair"]
    email         TEXT NOT NULL
);

CREATE TABLE booking (
    pnr           TEXT PRIMARY KEY,
    booked_at     TEXT NOT NULL,
    fare_class    TEXT NOT NULL CHECK (fare_class IN ('basic','main','premium','business')),
    fare_paid     REAL NOT NULL,
    currency      TEXT NOT NULL DEFAULT 'USD',
    group_type    TEXT NOT NULL CHECK (group_type IN ('solo','family','group')),
    has_children  INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','refunded'))
);

CREATE TABLE booking_passenger (
    pnr          TEXT NOT NULL REFERENCES booking(pnr),
    passenger_id TEXT NOT NULL REFERENCES passenger(id),
    PRIMARY KEY (pnr, passenger_id)
);

CREATE TABLE segment (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pnr        TEXT NOT NULL REFERENCES booking(pnr),
    flight_id  TEXT NOT NULL REFERENCES flight(id),
    sequence   INTEGER NOT NULL,                   -- 1 = first leg, 2 = connection
    status     TEXT NOT NULL CHECK (status IN ('confirmed','cancelled','rebooked','refunded'))
);
CREATE INDEX segment_pnr ON segment(pnr);
CREATE INDEX segment_flight ON segment(flight_id);

CREATE TABLE rebooking_action (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    pnr             TEXT NOT NULL,
    from_flight_id  TEXT NOT NULL,
    to_flight_id    TEXT NOT NULL,
    actor_role      TEXT NOT NULL,
    actor_id        TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE refund (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    pnr          TEXT NOT NULL,
    amount       REAL NOT NULL,
    reason       TEXT NOT NULL,
    actor_role   TEXT NOT NULL,
    actor_id     TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE compensation (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    pnr           TEXT NOT NULL,
    passenger_id  TEXT NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('voucher','miles')),
    amount        REAL NOT NULL,
    actor_role    TEXT NOT NULL,
    actor_id      TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE care_voucher (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    pnr           TEXT NOT NULL,
    passenger_id  TEXT NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('meal','hotel','transport')),
    amount        REAL NOT NULL,
    actor_role    TEXT NOT NULL,
    actor_id      TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    UNIQUE (pnr, passenger_id, kind)
);

CREATE TABLE approval (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type   TEXT NOT NULL,
    payload       TEXT NOT NULL,                   -- JSON
    requested_by  TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected','expired')),
    decided_by    TEXT,
    decided_at    TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE idempotency_key (
    key           TEXT PRIMARY KEY,
    endpoint      TEXT NOT NULL,
    request_hash  TEXT NOT NULL,
    status_code   INTEGER NOT NULL,
    response      TEXT NOT NULL                    -- JSON
);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def reset_working_db() -> None:
    """Copy the starting snapshot over the working database."""
    if not SNAPSHOT.exists():
        raise FileNotFoundError(f"No snapshot at {SNAPSHOT}. Run: python data/generate.py")
    WORKING.parent.mkdir(parents=True, exist_ok=True)
    tmp = WORKING.with_suffix(".tmp")
    shutil.copyfile(SNAPSHOT, tmp)
    tmp.replace(WORKING)


def ensure_working_db() -> None:
    if not WORKING.exists():
        reset_working_db()


@contextmanager
def connect(write: bool = False):
    """One connection per request. Writes take the lock up front (BEGIN IMMEDIATE), so two
    requests can't both see the last seat and both take it."""
    conn = sqlite3.connect(WORKING, timeout=10, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        if write:
            conn.execute("COMMIT")
    except BaseException:
        if write:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
