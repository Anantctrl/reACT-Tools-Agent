"""Entrypoint: wires registries + config, then runs an interactive session.

Usage:
    python main.py                       # start a persistent chat session
    python main.py "What is 12 * (7 + 3)?"  # single query, then exit

The session keeps the same agent (and its conversation history) alive across
turns. When the agent needs clarification it pauses with "ask_user" and
continues once you answer, instead of ending the chat.
"""

from __future__ import annotations

import asyncio
import sys

from api.request import call_groq
from react import ReActAgent, ReActConfig
from react.action.builtin import AskUserAction, ReflectAction, SaveMemoryAction
from react.action.registry import ActionRegistry
from react.tool.builtin import CalculatorTool, EchoTool
from react.tool.registry import ToolRegistry


def build_agent() -> ReActAgent:
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    tools.register(EchoTool())

    actions = ActionRegistry()
    actions.register(ReflectAction())
    actions.register(SaveMemoryAction())
    actions.register(AskUserAction())

    config = ReActConfig(max_llm_calls=10, max_tool_calls=8, debug=False)

    return ReActAgent(llm_call=call_groq, tool_registry=tools, action_registry=actions, config=config)


async def main() -> None:
    agent = build_agent()

    if sys.argv[1:]:
        query = " ".join(sys.argv[1:])
        answer = await agent.run(query)
        print(answer)
        return

    print("ReAct session started. Type 'exit' or 'quit' to end.")
    while True:
        try:
            query = await asyncio.to_thread(input, "You> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        query = query.strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            break

        answer = await agent.run(query)
        print(f"Agent> {answer}")


if __name__ == "__main__":
    asyncio.run(main())
