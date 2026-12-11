"""The ReAct loop by hand: reason, act, observe, until the model stops asking for tools.

Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch03_react_loop.step2_loop_by_hand
"""

import boto3
import httpx

from agent import config

TOOLS = {"tools": [{"toolSpec": {
    "name": "get_reservation",
    "description": "Look up one WiredPanda reservation by its 6-character record locator (PNR).",
    "inputSchema": {"json": {"type": "object", "required": ["pnr"],
                             "properties": {"pnr": {"type": "string"}}}},
}}]}
MAX_TURNS = 5


def run(bedrock, api, question: str) -> str:
    messages = [{"role": "user", "content": [{"text": question}]}]
    for _ in range(MAX_TURNS):
        reply = bedrock.converse(modelId=config.model_id(), messages=messages,
                                 toolConfig=TOOLS, inferenceConfig={"maxTokens": 2048})
        message = reply["output"]["message"]
        messages.append(message)                       # keep everything, thinking included
        if reply["stopReason"] != "tool_use":          # Stop: no tool asked for
            return "".join(b["text"] for b in message["content"] if "text" in b)
        results = []
        for block in message["content"]:               # Act: run each tool the model asked for
            if "toolUse" in block:
                call = block["toolUse"]
                body = api.get(f"/reservations/{call['input']['pnr']}").json()
                results.append({"toolResult": {"toolUseId": call["toolUseId"],
                                               "content": [{"json": body}]}})
        messages.append({"role": "user", "content": results})  # Observe: send the results back
    return f"Stopped after {MAX_TURNS} turns without a final answer."


if __name__ == "__main__":
    bedrock = boto3.client("bedrock-runtime", region_name=config.aws_region())
    api = httpx.Client(base_url=config.api_url())
    print(run(bedrock, api, "Is the Padilla family's flight still on? PNR PDLFAM."))
