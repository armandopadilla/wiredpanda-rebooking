"""Load policies/rulebook.yaml once."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

RULEBOOK_PATH = Path(__file__).resolve().parents[1] / "policies" / "rulebook.yaml"


@lru_cache(maxsize=1)
def load_rulebook() -> dict:
    return yaml.safe_load(RULEBOOK_PATH.read_text())


def goodwill_limit(role: str, controllable: bool) -> float:
    limits = load_rulebook()["goodwill_compensation"]["limits"]
    return float(limits.get(role, {}).get("controllable" if controllable else "weather", 0))


def refund_supervisor_threshold() -> float:
    return float(load_rulebook()["fare_refunds"]["supervisor_approval_above"])


def care_rules() -> dict:
    return load_rulebook()["care"]


def partner_only_after_hours() -> int:
    return int(load_rulebook()["rebooking"]["partner_only_after_hours"])
