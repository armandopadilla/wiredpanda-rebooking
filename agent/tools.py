"""Tools the agent can ask the harness to run. Chapter 3 has one read tool."""

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent import config

_http = None  # the HTTP client for the WiredPanda API; tests swap in their own


def http():
    global _http
    if _http is None:
        _http = httpx.Client(base_url=config.api_url(), timeout=10)
    return _http


class ReservationInput(BaseModel):
    pnr: str = Field(description="The 6-character record locator, e.g. PDLFAM",
                     pattern=r"^[A-Za-z0-9]{6}$")


@tool(args_schema=ReservationInput)
def get_reservation(pnr: str) -> dict:
    """Look up one WiredPanda reservation by its record locator (PNR).

    Returns the booking, its passengers and its flight segments with their current
    status. If the lookup fails, returns {"error": {"code", "message", "retryable"}}.
    """
    try:
        response = http().get(f"/reservations/{pnr.upper()}")
    except httpx.HTTPError as e:
        return {"error": {"code": "api_unreachable", "message": str(e), "retryable": True}}
    return response.json()  # a booking, or the API's error body: both go back to the model
