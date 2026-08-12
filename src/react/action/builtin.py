"""Reference action implementations."""

from __future__ import annotations

import asyncio
from typing import Any

from react.models import ActionResult
from react.state import AgentState


class ReflectAction:
    """No-op that lets the model 'think out loud' as a discrete recorded step
    without calling a tool. Useful when you want reflection to show up in
    history_as_text() distinctly from a tool observation.
    """
    name = "reflect"
    description = "Record a reflection without taking any external action."

    async def execute(self, state: AgentState, thought: str = "", **_: Any) -> ActionResult:
        return ActionResult(success=True, message=thought or "(no thought provided)")


class SaveMemoryAction:
    """Persist a key/value into state.scratch for later steps to read back."""
    name = "save_memory"
    description = "Save a fact to scratch memory. Args: key (string), value (string)."

    async def execute(self, state: AgentState, key: str = "", value: str = "", **_: Any) -> ActionResult:
        if not key:
            return ActionResult(success=False, error="save_memory requires a 'key'.")
        state.scratch[key] = value
        return ActionResult(success=True, message=f"Saved '{key}'.")


class AskUserAction:
    """Human-in-the-loop: pauses the run to ask the user a clarifying
    question, then feeds the answer back in as the observation so the
    loop continues instead of ending.
    """
    name = "ask_user"
    description = "Ask the human user a clarifying question. Args: question (string)."

    async def execute(self, state: AgentState, question: str = "", **_: Any) -> ActionResult:
        if not question:
            return ActionResult(success=False, error="ask_user requires a 'question'.")

        print(f"\n[Agent asks] {question}")
        answer = await asyncio.to_thread(input, "Your answer: ")

        return ActionResult(
            success=True,
            message=answer.strip() or "(user gave no answer)",
        )
