"""Settings for the rebooking agent, read from environment variables (see .env.example)."""

import os

# Claude Sonnet 5.5 through the global inference profile. In most US Regions the bare
# model ID (anthropic.claude-sonnet-5-5) isn't offered, so the ID needs a prefix (bible, section 7).
DEFAULT_MODEL_ID = "global.anthropic.claude-sonnet-5-5"


def model_id() -> str:
    return os.environ.get("WIREDPANDA_MODEL_ID", DEFAULT_MODEL_ID)


def aws_region() -> str:
    return os.environ.get("AWS_REGION", "us-east-1")


def api_url() -> str:
    return os.environ.get("WIREDPANDA_API_URL", "http://127.0.0.1:8000")
