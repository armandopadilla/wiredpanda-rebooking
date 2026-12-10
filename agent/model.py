"""The chat model the agent thinks with: Claude on Amazon Bedrock."""

from botocore.config import Config
from langchain_aws import ChatBedrockConverse

from agent import config


def make_model(max_tokens: int = 4096) -> ChatBedrockConverse:
    """Claude Sonnet 5.5 on Bedrock.

    max_tokens caps one reply. Thinking can't be turned off on Sonnet 5.5, and thinking
    tokens count toward this cap, so don't set it too low.
    """
    return ChatBedrockConverse(
        model=config.model_id(),
        region_name=config.aws_region(),
        max_tokens=max_tokens,
        # AWS SDK clients give up after 60 seconds by default; a long Claude call can take longer.
        config=Config(read_timeout=3600),
    )
