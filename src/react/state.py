"""AgentState — the one object every component receives.

Design note: this is intentionally a *mutable* object (not frozen),
because the whole point is that executors and the loop append to it
as the run progresses. If you later add parallel tool execution,
revisit this — concurrent mutation of shared state needs a lock or
an immutable-append pattern (e.g. return a new state each step
instead of mutating in place). For a single-threaded loop, plain
mutation is fine and much easier to read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from react.config import ReActConfig
from react.exceptions import BudgetExceededError
from react.models import (
    ActionDecision,
    ActionResult,
    Decision,
    FinalDecision,
    ToolDecision,
    ToolResult,
)


def _render_action(decision: Decision) -> str | None:
    """Render a decision as an Action line, or None for a FinalDecision."""
    if isinstance(decision, (ToolDecision, ActionDecision)):
        args = json.dumps(decision.arguments, sort_keys=True)
        return f"{decision.name}({args})"
    return None


@dataclass
class StepRecord:
    """One full step of the loop: what was decided, what happened."""
    decision: Decision
    result: ToolResult | ActionResult | None
    observation: str


@dataclass
class AgentState:
    query: str
    config: ReActConfig

    # history
    steps: list[StepRecord] = field(default_factory=list)

    # budget counters
    llm_calls: int = 0
    tool_calls: int = 0

    # bookkeeping for loop detection: list of (kind, name, args-repr)
    visited: list[tuple[str, str, str]] = field(default_factory=list)

    # termination
    finished: bool = False
    answer: str | None = None

    # completed turns: (user query, assistant final answer) pairs for the
    # session dialogue. Persists across run() calls so the chat continues.
    turns: list[tuple[str, str]] = field(default_factory=list)

    # arbitrary scratch space for actions like SaveMemory/CompressMemory
    scratch: dict[str, Any] = field(default_factory=dict)

    # -- budget -------------------------------------------------------

    def can_continue(self) -> bool:
        if self.finished:
            return False
        return (
            self.llm_calls < self.config.max_llm_calls
            and self.tool_calls <= self.config.max_tool_calls
        )

    def consume_llm(self) -> None:
        self.llm_calls += 1
        if self.llm_calls > self.config.max_llm_calls:
            raise BudgetExceededError(
                f"LLM call budget exceeded ({self.config.max_llm_calls})"
            )

    def consume_tool(self) -> None:
        self.tool_calls += 1
        if self.tool_calls > self.config.max_tool_calls:
            raise BudgetExceededError(
                f"Tool call budget exceeded ({self.config.max_tool_calls})"
            )

    # -- history --------------------------------------------------------

    def record(self, decision: Decision, result, observation: str) -> None:
        self.steps.append(StepRecord(decision=decision, result=result, observation=observation))

    def finish(self, answer: str) -> None:
        self.finished = True
        self.answer = answer
        self.turns.append((self.query, answer))

    # -- rendering for the next prompt -----------------------------------

    def dialogue_as_text(self) -> str:
        """Render completed turns as User/Assistant dialogue for the prompt."""
        lines: list[str] = []
        for query, answer in self.turns:
            lines.append(f"User: {query}")
            lines.append(f"Assistant: {answer}")
        return "\n".join(lines)

    def history_as_text(self) -> str:
        """Render prior steps as Thought/Action/Observation text for the prompt.

        Completed turns (final decisions with a real answer) are skipped here —
        they're already rendered as dialogue by dialogue_as_text(). Parse-failure
        sentinels (empty answer) stay so their feedback reaches the model.
        """
        lines: list[str] = []
        for i, step in enumerate(self.steps, start=1):
            if isinstance(step.decision, FinalDecision) and step.decision.answer:
                continue
            if self.config.store_reasoning:
                lines.append(f"Thought {i}: {step.decision.reason}")
            action = _render_action(step.decision)
            if action is not None:
                lines.append(f"Action {i}: {action}")
            lines.append(f"Observation {i}: {step.observation}")
        return "\n".join(lines)
