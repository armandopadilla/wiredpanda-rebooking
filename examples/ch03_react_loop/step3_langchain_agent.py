"""The same loop with LangChain: create_agent runs reason, act, observe for us.

Start the API first (uvicorn api.main:app), then:
Run: python -m examples.ch03_react_loop.step3_langchain_agent
"""

from agent.agent import ask, build_agent


def main(agent, question: str) -> str:
    state = ask(agent, question)
    for m in state["messages"]:                    # the trajectory: every step of the loop
        calls = getattr(m, "tool_calls", None)
        print(f"{m.type:>5}: {calls or str(m.content)[:100]}")
    return state["messages"][-1].text              # the final answer


if __name__ == "__main__":
    print(main(build_agent(), "Is the Padilla family's flight still on? PNR PDLFAM."))
