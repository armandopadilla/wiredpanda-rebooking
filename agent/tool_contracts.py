"""The tool contract: what the model is promised about each tool, saved to a file.

A tool's name, description and argument schema are an API the model depends on. Rename an
argument or reword a description and the agent's behavior can change with no code error.
agent/tool_contracts.json holds the last agreed version; tests/test_ch05_tools.py fails when the
tools drift from it. To change a contract on purpose: bump TOOL_CONTRACT_VERSION in
agent/tools.py, run this file, rerun the evals, and commit the three together.
Run: python -m agent.tool_contracts
"""

import json
from pathlib import Path

from langchain_core.utils.function_calling import convert_to_openai_tool

from agent.tools import TOOL_CONTRACT_VERSION, TOOLS

PATH = Path(__file__).with_name("tool_contracts.json")


def current() -> dict:
    return {"version": TOOL_CONTRACT_VERSION,
            "tools": {t.name: convert_to_openai_tool(t)["function"] for t in TOOLS}}


def saved() -> dict:
    return json.loads(PATH.read_text())


def main() -> None:
    PATH.write_text(json.dumps(current(), indent=2, sort_keys=True) + "\n")
    print(f"Wrote {PATH.name}: version {TOOL_CONTRACT_VERSION}, {len(TOOLS)} tools")


if __name__ == "__main__":
    main()
