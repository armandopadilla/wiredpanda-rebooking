"""Risk-based approval rules (chapter 5): what each write needs before it may run.

The tier comes from what kind of action it is, not from how the request sounds:
- PASSENGER_WORDS: the passenger's own words must ask for it. The tool checks that the words the
  model quotes really are in the passenger's latest message, so the model can't invent consent.
  A rebooking the passenger asked for runs at once; a refund they didn't ask for waits until
  their next message says yes (bible D35).
- OWED: the rulebook owes it, so nobody has to ask (meals, hotel and transport after an
  airline-caused cancellation). The API still checks eligibility.
- NOTHING: asking a person to approve something changes nothing by itself.

Above the agent's own limits (goodwill over its limit, refunds over $2,000) the API refuses the
agent's role, and the tool points the model to request_approval. Chapter 8 replaces the second
message with a real approval step: interrupts, a checkpointer and a supervisor.
"""

from __future__ import annotations

import re
from enum import Enum


class Needs(str, Enum):
    PASSENGER_WORDS = "the passenger's own words asking for it"
    OWED = "nothing: the rulebook owes it"
    NOTHING = "nothing: it only asks a person"


RULES = {
    "rebook_passenger": Needs.PASSENGER_WORDS,
    "issue_refund": Needs.PASSENGER_WORDS,
    "issue_compensation": Needs.PASSENGER_WORDS,
    "issue_care_voucher": Needs.OWED,
    "request_approval": Needs.NOTHING,
}

# API error codes that mean "a person must approve this", not "this is wrong".
NEEDS_APPROVAL = {"approval_required", "over_limit", "escalation_required"}


def _norm(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", re.sub(r"[^\w$'\s]", " ", text.lower())).strip()


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if isinstance(part, dict))


def latest_passenger_message(messages: list) -> str:
    """The text of the last message the passenger (or gate agent) sent."""
    for m in reversed(messages):
        if getattr(m, "type", None) == "human":
            return _text(m.content)
    return ""


def consent_problem(quote: str, messages: list) -> str | None:
    """None if `quote` is the passenger's own words from their latest message; otherwise why not."""
    said = latest_passenger_message(messages)
    if not _norm(quote):
        return "no words from the passenger were quoted"
    if _norm(quote) not in _norm(said):
        return "the quoted words aren't in the passenger's latest message"
    return None
