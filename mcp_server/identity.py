"""Who is calling the MCP server (chapter 7, bible D45).

When a passenger signs in, the WiredPanda app gives the chat a short-lived token: it names the
passenger and the conversation, and its audience is this server and nothing else. The server
checks the token on every request and reads the caller from it, never from a tool's arguments,
so the model can't name another passenger.

The app here is played by issue_token(), which signs with a key kept in var/ so you can run
everything on your own machine. A real deployment gets its tokens from an identity provider
through OAuth, and the server only needs that provider's public key.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastmcp.server.auth.providers.jwt import JWTVerifier, RSAKeyPair
from fastmcp.server.dependencies import get_access_token

from agent import api_client
from agent.api_client import Caller

ISSUER = "https://app.wiredpanda.example"  # who signs the tokens: the WiredPanda app
AUDIENCE = "wiredpanda-mcp"                 # who they are for: this server, and nothing else
TOKEN_MINUTES = 15
STAFF_ROLES = {"gate_agent"}                # staff aren't limited to one passenger's bookings (bible D38)

_KEY_DIR = Path(os.environ.get("WIREDPANDA_VAR", Path(__file__).resolve().parents[1] / "var"))
_keys: RSAKeyPair | None = None


def dev_keys() -> RSAKeyPair:
    """The local signing key, made once and kept in var/ (git ignores it). Never use it in production."""
    global _keys
    if _keys is None:
        private, public = _KEY_DIR / "mcp_dev_key.pem", _KEY_DIR / "mcp_dev_key.pub"
        if private.exists() and public.exists():
            from pydantic import SecretStr
            _keys = RSAKeyPair(private_key=SecretStr(private.read_text()), public_key=public.read_text())
        else:
            _keys = RSAKeyPair.generate()
            _KEY_DIR.mkdir(parents=True, exist_ok=True)
            private.write_text(_keys.private_key.get_secret_value())
            private.chmod(0o600)
            public.write_text(_keys.public_key)
    return _keys


def verifier(keys: RSAKeyPair | None = None) -> JWTVerifier:
    """Checks every request's token: signed by the app's key, for this server, not expired."""
    return JWTVerifier(public_key=(keys or dev_keys()).public_key, issuer=ISSUER, audience=AUDIENCE)


def issue_token(conversation_id: str, passenger_id: str | None = None, role: str = "passenger",
                staff_id: str | None = None, keys: RSAKeyPair | None = None, minutes: int = TOKEN_MINUTES) -> str:
    """What the WiredPanda app does when someone signs in to chat: a passenger, or a gate agent."""
    if role == "passenger" and not passenger_id:
        raise ValueError("a passenger token needs the passenger's ID")
    if role != "passenger" and role not in STAFF_ROLES:
        raise ValueError(f"unknown role {role!r}")
    return (keys or dev_keys()).create_token(
        subject=passenger_id if role == "passenger" else (staff_id or role), issuer=ISSUER, audience=AUDIENCE,
        expires_in_seconds=minutes * 60, additional_claims={"role": role, "sid": conversation_id})


def current_caller() -> tuple[Caller, str | None]:
    """The caller and conversation for this request, from its verified token.

    A passenger's bookings come from the API on every call (GET /passengers/{id}/bookings), not
    from the token, so a booking made mid-chat counts at once. The server writes to the API as
    the agent (role `agent`), like the agent's own tools did, so the agent's limits still apply."""
    token = get_access_token()
    if token is None:  # no HTTP request with a token: over stdio, for example
        raise PermissionError("no signed-in caller: this server needs a token from the WiredPanda app")
    claims = token.claims
    conversation = claims.get("sid")
    if claims.get("role") in STAFF_ROLES:
        return Caller(actor_id="wiredpanda-mcp", conversation_id=conversation), conversation
    passenger_id = claims["sub"]
    answer = api_client.get(f"/passengers/{passenger_id}/bookings")
    if error := answer.get("error"):
        if error.get("code") == "passenger_not_found":
            raise PermissionError(f"the signed-in passenger {passenger_id} isn't known to the airline")
        # Anything else is the API's problem, not the passenger's: say what it said. (A 404 with no
        # error code here usually means an API started before chapter 7 added this endpoint.)
        raise RuntimeError(f"couldn't look up the signed-in passenger's bookings: {error.get('code')}: "
                           f"{str(error.get('message'))[:160]}")
    profile = api_client.get(f"/passengers/{passenger_id}")
    name = f"{profile.get('first_name', '')} {profile.get('last_name', '')}".strip() or None
    return (Caller(actor_id="wiredpanda-mcp", passenger_id=passenger_id, passenger_name=name,
                   bookings=tuple(b["pnr"] for b in answer["bookings"]), conversation_id=conversation),
            conversation)
