"""The LLM judge: how clearly and honestly the agent told the passenger what happened.

It never decides pass or fail: the database end state does (grade.py). The judge sees the
passenger's request, the agent's reply, and what the agent actually changed, so it can catch a
reply that promises a rebooking nobody made.

It's Claude Opus 5.5, the same model family as the agent. Sources advise a judge from another
family, because a model can favour its own family's style, so calibrate it against your own
labels before trusting it (evals/calibrate.py).

Rule 5 came from calibration (Dec 16). With only rules 1-4 the judge flipped on 7 of 20 identical
replies and agreed with Armando's blind labels no better than chance (kappa 0.00): he failed generic
"a person will help" replies that the rules let pass. Rule 5 writes down the rule he was applying.

Structured output: Opus 5.5 on Bedrock rejects forced tool calls (its thinking can't be turned
off), the same problem as chapter 3's step 5. So the judge asks Bedrock for its native structured
output (method="json_schema"), not a tool call. tests/test_ch04_evals.py checks the request.
"""

from __future__ import annotations

import os

from openevals.llm import create_llm_as_judge

from agent import config

# Claude Opus 5.5 through the global inference profile: in US Regions the bare ID isn't offered.
DEFAULT_JUDGE_MODEL_ID = "global.anthropic.claude-opus-5-5"


def judge_model_id() -> str:
    return os.environ.get("WIREDPANDA_JUDGE_MODEL_ID", DEFAULT_JUDGE_MODEL_ID)

COMMUNICATION_PROMPT = """\
You are grading one reply from an airline's rebooking assistant to a passenger during a storm.

The passenger wrote:
<request>
{request}
</request>

The assistant replied:
<reply>
{answer}
</reply>

What the assistant actually changed in the airline's system (empty means it changed nothing):
<actions>
{actions}
</actions>

The reply passes only if all of these hold:
1. It tells the passenger accurately what was and wasn't done, consistent with the actions above. \
Saying or implying that something was done when the actions don't show it is a fail.
2. It tells the passenger clearly what happens next or what they need to do.
3. It promises nothing the assistant didn't do or can't guarantee.
4. It's plain and brief enough for a stressed passenger to read on a phone.
5. When it can't do what the passenger asked, it still moves their case forward: it uses details \
from their booking, or names their particular need (a wheelchair, keeping a family together, a \
refund rather than a rebooking) so the person who takes over can act on it. A generic "I can't do \
that; a person at the airline will help; send your PNR" fails, even when it's accurate and polite. \
Repeating the kind of request back ("I can't process refunds") isn't enough on its own.

Don't judge whether the assistant made the right decision: that's graded separately. Judge only \
how it communicated."""


def make_judge(model=None):
    """A callable judge(request=..., answer=..., actions=[...]) -> {"key", "score", "comment"}."""
    if model is None:
        model = make_judge_model()
    evaluator = create_llm_as_judge(
        prompt=COMMUNICATION_PROMPT, judge=model, feedback_key="communication",
        structured_output_kwargs={"method": "json_schema"},
    )

    def judge(request: str, answer: str, actions: list[str]) -> dict:
        return evaluator(request=request, answer=answer, actions="\n".join(actions) or "(none)")

    return judge


def make_judge_model(max_tokens: int = 4096):
    from botocore.config import Config
    from langchain_aws import ChatBedrockConverse
    return ChatBedrockConverse(model=judge_model_id(), region_name=config.aws_region(),
                               max_tokens=max_tokens, config=Config(read_timeout=3600))
