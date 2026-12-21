"""How the agent's tools talk to the WiredPanda API (chapter 5).

Three jobs, kept out of the tools themselves:
- Who is calling. Every write sends X-Role and X-Actor-Id. They come from the run's context, never
  from arguments the model fills in, and the API decides what that role may do.
- Which errors are worth retrying. The API marks each error retryable or not. Retryable ones (429,
  503, a dropped connection) raise TransientAPIError so ToolRetryMiddleware can try again; every
  other error goes back to the model as data, because retrying it can't change the answer.
- Retrying writes safely. Every write sends an Idempotency-Key that names the action, not the
  attempt, so a retry, or the model asking for the same write twice, can't book anything twice.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import httpx

from agent import config

_http = None  # the HTTP client for the WiredPanda API; tests swap in their own


def http():
    global _http
    if _http is None:
        _http = httpx.Client(base_url=config.api_url(), timeout=10)
    return _http


@dataclass(frozen=True)
class Caller:
    """Who the agent acts as, and who is signed in. The model never sets these.

    A passenger writing from the WiredPanda app is signed in, so the app knows who they are and
    which bookings are theirs, the way a real chat channel does (bible D38). That comes from the
    app, never from the message, which anyone could type."""
    role: str = "agent"
    actor_id: str = "wiredpanda-agent"
    passenger_id: str | None = None
    passenger_name: str | None = None
    bookings: tuple[str, ...] = ()
    # Set by the app for the whole chat session (chapter 6). The tools build idempotency keys from it,
    # because compaction can replace the conversation's first message, and with it that message's ID.
    conversation_id: str | None = None


class TransientAPIError(Exception):
    """A failure that may go away if we wait and try again: rate limited, briefly down, unreachable."""

    def __init__(self, error: dict):
        super().__init__(f"{error['code']}: {error['message']}")
        self.error = error


def idempotency_key(conversation: str, action: str, args: dict) -> str:
    """One key per action in a conversation: the same rebooking asked for twice gets the same key,
    so the API does it once and returns the first result the second time."""
    canonical = json.dumps({"conversation": conversation, "action": action, "args": args}, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def _result(response: httpx.Response) -> dict:
    body = response.json()
    if response.is_success:
        return body
    error = body.get("error") or {"code": "http_error", "message": response.text[:200], "retryable": False}
    if error.get("retryable"):
        raise TransientAPIError(error)
    return {"error": error}  # permanent: the model reads it and decides what to tell the passenger


def get(path: str, **params) -> dict:
    try:
        return _result(http().get(path, params={k: v for k, v in params.items() if v is not None}))
    except httpx.TransportError as e:
        raise TransientAPIError({"code": "api_unreachable", "message": str(e), "retryable": True}) from e


def write(path: str, body: dict, caller: Caller, key: str) -> dict:
    headers = {"X-Role": caller.role, "X-Actor-Id": caller.actor_id, "Idempotency-Key": key}
    try:
        return _result(http().post(path, json=body, headers=headers))
    except httpx.TransportError as e:
        # The write may or may not have happened. Retrying is safe only because the key is the same.
        raise TransientAPIError({"code": "api_unreachable", "message": str(e), "retryable": True}) from e
