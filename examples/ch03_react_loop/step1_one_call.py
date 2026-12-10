"""Before the loop: one call. The model answers once and can't look anything up.

Run: python -m examples.ch03_react_loop.step1_one_call
"""

import boto3

from agent import config

QUESTION = "Is the Padilla family's flight to Orlando still on? Record locator PDLFAM."


def one_call(bedrock, question: str) -> str:
    response = bedrock.converse(
        modelId=config.model_id(),
        messages=[{"role": "user", "content": [{"text": question}]}],
        inferenceConfig={"maxTokens": 2048},
    )
    blocks = response["output"]["message"]["content"]
    return "".join(b["text"] for b in blocks if "text" in b)  # skip thinking blocks


if __name__ == "__main__":
    bedrock = boto3.client("bedrock-runtime", region_name=config.aws_region())
    print(one_call(bedrock, QUESTION))  # it can only guess, or say it doesn't know
