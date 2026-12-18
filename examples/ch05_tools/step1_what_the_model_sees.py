"""What the model sees of a tool: its name, its description and its arguments. Nothing else.

The write tools take a `runtime` argument (who the agent acts as, the conversation so far).
LangChain fills it in when the tool runs and leaves it out of the definition the model reads,
so the model can't choose its own role or invent a passenger's consent.
Needs nothing running.
Run: python -m examples.ch05_tools.step1_what_the_model_sees
"""

import json

from langchain_core.utils.function_calling import convert_to_openai_tool

from agent.tools import TOOLS, rebook_passenger


def model_view(tool) -> dict:
    return convert_to_openai_tool(tool)["function"]


def main() -> dict:
    view = model_view(rebook_passenger)
    print(json.dumps(view, indent=2))
    print("\n'runtime' in what the model sees:", "runtime" in view["parameters"]["properties"])
    sizes = {t.name: len(json.dumps(model_view(t))) for t in TOOLS}
    print(f"\n{len(TOOLS)} tools, {sum(sizes.values())} characters of definitions sent with every model call:")
    for name, size in sizes.items():
        print(f"  {name:22} {size:5}")
    return view


if __name__ == "__main__":
    main()
