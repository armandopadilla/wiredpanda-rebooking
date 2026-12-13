"""The generator must be deterministic and tell the storm story: the same flights, cancellations and passengers every time."""

import hashlib
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from generate import generate  # noqa: E402


def table_digest(path: Path) -> str:
    conn = sqlite3.connect(path)
    h = hashlib.sha256()
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        for row in conn.execute(f"SELECT * FROM {table} ORDER BY 1"):
            h.update(repr(row).encode())
    conn.close()
    return h.hexdigest()


def test_same_seed_same_data(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    generate(a)
    generate(b)
    assert table_digest(a) == table_digest(b)


def test_story_numbers(tmp_path):
    s = generate(tmp_path / "s.db")
    conn = sqlite3.connect(tmp_path / "s.db")
    wpd_weather = conn.execute(
        "SELECT COUNT(*) FROM disruption d JOIN flight f ON f.id = d.flight_id WHERE f.carrier='WPD' AND cause='weather'"
    ).fetchone()[0]
    assert 35 <= wpd_weather <= 50  # "about 40"
    assert s["cancelled_day2_maintenance"] == 20
    assert 5000 <= s["affected_passengers_day1"] + s["affected_passengers_day2"] <= 7000  # "about 6,000"
    # Weather is never controllable; maintenance always is
    assert conn.execute("SELECT COUNT(*) FROM disruption WHERE cause='weather' AND controllable=1").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM disruption WHERE cause='maintenance' AND controllable=0").fetchone()[0] == 0


def test_committed_snapshot_matches_generator(tmp_path):
    """If this fails, someone changed generate.py without regenerating data/wiredpanda.sqlite."""
    committed = Path(__file__).resolve().parents[1] / "data" / "wiredpanda.sqlite"
    fresh = tmp_path / "fresh.db"
    generate(fresh)
    assert table_digest(committed) == table_digest(fresh)
