"""Idempotency: the same rebooking sent twice happens once.

A write can time out after the API did the work. Retrying is safe only if the API can tell
"the same request again" from "a new request". The key is a hash of the conversation, the tool
and its arguments, so a retry (or a model that calls the tool twice) sends the same key, and
the API answers the second call with the first call's result.
No model is called: the tool runs directly, with the runtime LangChain would give it.
Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch05_tools.step3_idempotency
"""

from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage

from agent import api_client
from agent.api_client import Caller
from agent.tools import rebook_passenger

PNR, FROM, TO = "4FKYHL", "WPD1042-2027-01-15", "WPD1046-2027-01-15"
SAID = "WPD 1042 got cancelled. Please put me on WPD 1046."


def runtime(conversation_id: str) -> ToolRuntime:
    messages = [HumanMessage(SAID, id=conversation_id)]
    return ToolRuntime(state={"messages": messages}, context=Caller(), config={}, stream_writer=None,
                       tool_call_id="call-1", store=None)


def rebook(conversation_id: str) -> dict:
    return rebook_passenger.invoke({"pnr": PNR, "from_flight_id": FROM, "to_flight_id": TO,
                                    "passenger_request": "Please put me on WPD 1046",
                                    "runtime": runtime(conversation_id)})


def rebookings() -> int:
    return len(api_client.http().get(f"/admin/state/{PNR}").json()["rebookings"])


def main() -> tuple[int, int]:
    api_client.http().post("/admin/reset").raise_for_status()
    first, second = rebook("conversation-A"), rebook("conversation-A")
    print("Same conversation, same action, twice:", first["status"], second["status"],
          "| same answer:", first["result"] == second["result"], "| rebookings:", rebookings())
    same = rebookings()
    third = rebook("conversation-B")
    print("A new conversation asks again:", third["status"], "-", third["message"],
          third["error"] and third["error"]["code"], "| rebookings:", rebookings())
    return same, rebookings()


if __name__ == "__main__":
    main()
