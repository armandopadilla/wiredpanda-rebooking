"""Chapter 6: what goes into the model's context, and how it stays small as a conversation grows.

Three tools, from cheapest to most drastic:
1. Send less in the first place: tool results keep only the fields the agent decides with.
2. Clear old tool results from what the model sees. The conversation keeps them; the model gets a
   short placeholder instead. Results of writes are never cleared: they're the record of what was done.
3. Summarize the oldest messages when the conversation gets long (compaction). The summary is a
   reminder, not a record: the booking in the API stays the source of truth, and the agent looks it
   up again before acting on it.
"""

from langchain.agents.middleware import ContextEditingMiddleware, SummarizationMiddleware
from langchain.agents.middleware.context_editing import ClearToolUsesEdit

# ---------------------------------------------------------------- 1. send less

FLIGHT_FIELDS = ("flight_id", "carrier", "scheduled_departure", "scheduled_arrival", "seats_available")


def slim_flights(result: dict) -> dict:
    """Keep the fields the agent picks a flight with. The rest repeats what it asked for (origin,
    destination), repeats another field (flight_number is in flight_id) or never varies in a search
    result (status: only bookable flights come back)."""
    if not isinstance(result, dict) or "flights" not in result:
        return result  # an error, or something new: pass it through untouched
    return {"flights": [{k: f[k] for k in FLIGHT_FIELDS if k in f} for f in result["flights"]]}


# ---------------------------------------------------------------- 2. clear old tool results

class ClearEarlierTurns(ClearToolUsesEdit):
    """ClearToolUsesEdit, but only for turns that are over.

    The library's edit keeps the `keep` most recent tool results and clears the rest, wherever they
    are. In a turn that needs more than `keep` lookups (two bookings, their disruptions, a search for
    each), it clears the turn's own early results while the agent still needs them. The agent looks
    them up again, which clears others, and it loops until it hits the turn limit. So the current
    turn, everything from the newest human message on, is never touched."""

    def apply(self, messages, *, count_tokens) -> None:
        if count_tokens(messages) <= self.trigger:
            return
        start = next((i for i in range(len(messages) - 1, -1, -1)
                      if getattr(messages[i], "type", "") == "human"), 0)
        earlier = messages[:start]
        ClearToolUsesEdit(trigger=-1, keep=self.keep, exclude_tools=self.exclude_tools,
                          placeholder=self.placeholder).apply(earlier, count_tokens=count_tokens)
        messages[:start] = earlier


def clear_old_tool_results(trigger_tokens: int = 12_000, keep: int = 3) -> ContextEditingMiddleware:
    """Once the conversation passes `trigger_tokens`, the model sees "[cleared]" in place of earlier
    turns' tool results, except the `keep` most recent of them. The current turn's results are never
    cleared. Only what the model sees changes, never the saved conversation. Write tools are
    excluded: what was rebooked or refunded must stay in view."""
    from agent.tools import WRITE_TOOLS  # here, not at the top: agent/tools.py imports slim_flights from this file
    return ContextEditingMiddleware(edits=[ClearEarlierTurns(
        trigger=trigger_tokens, keep=keep, exclude_tools=tuple(t.name for t in WRITE_TOOLS))])


# ---------------------------------------------------------------- 3. compaction

SUMMARY_PROMPT = """You are compacting the conversation of a WiredPanda Airline rebooking agent. \
The messages below will be replaced by your summary, so keep what the agent needs to carry on and \
nothing else.

Write these sections:

## HANDLED
One line per booking already dealt with: record locator, passenger name, what was done \
(rebooked from and to which flight, refund amount, vouchers, approval requested) or "nothing done, \
asked the passenger first" and what was offered.

## OPEN
Anything promised or asked and not yet finished, with the record locator.

## RULES THAT CAME UP
Decisions about the rulebook that will matter again (for example, a flight's cause: weather or \
maintenance). Don't restate the rulebook itself.

Copy record locators, flight IDs and amounts exactly. Leave out tool output that only led to a \
decision; the decision is what matters. If a section is empty, write "None".

<messages>
{messages}
</messages>"""


class SummarizeBetweenTurns(SummarizationMiddleware):
    """Summarize only when a new message has just arrived, never in the middle of a turn.

    SummarizationMiddleware checks its trigger before every model call, so mid-turn it can sweep the
    request being worked on into the summary. Then the model loses the passenger's words, and so does
    the consent check, which looks for them in the latest human message. Between turns the request
    is the newest message, and it's always kept."""

    @staticmethod
    def _turn_starting(state) -> bool:
        messages = state.get("messages") or []
        return bool(messages) and getattr(messages[-1], "type", "") == "human"

    def before_model(self, state, runtime):
        return super().before_model(state, runtime) if self._turn_starting(state) else None

    async def abefore_model(self, state, runtime):
        return await super().abefore_model(state, runtime) if self._turn_starting(state) else None


def summarize_old_messages(model, trigger_tokens: int = 30_000, keep_messages: int = 20) -> SummarizationMiddleware:
    """Replace the oldest messages with a summary once the conversation passes `trigger_tokens`,
    keeping the newest `keep_messages`, between turns only. The trigger has to be set: with the
    default (None) the middleware never summarizes at all."""
    return SummarizeBetweenTurns(model, trigger=("tokens", trigger_tokens), keep=("messages", keep_messages),
                                 summary_prompt=SUMMARY_PROMPT)


COMPACTION_NOTE = """
Long conversations are compacted: older messages may be replaced by a summary. The summary is a \
reminder, not a record. Before you change a booking mentioned only in the summary, look it up again \
with get_reservation; the booking in the system is the truth.
"""


def compaction_middleware(summary_model, trigger_tokens: int = 30_000, keep_messages: int = 20,
                          clear_after_tokens: int = 12_000) -> list:
    """Both halves together: clear old tool results first (cheap, nothing lost for good), and
    summarize only when the conversation keeps growing anyway."""
    return [summarize_old_messages(summary_model, trigger_tokens, keep_messages),
            clear_old_tool_results(clear_after_tokens)]
