"""Core data models: what the LLM decides, and what execution returns.

Two families, deliberately symmetric:

    Decision  (what the model wants to do)   -> ToolDecision / ActionDecision / FinalDecision
    Result    (what happened when we did it) -> ToolResult / ActionResult

Everything the agent loop consumes has a `success: bool`, so it never
needs to know whether it's holding a ToolResult or ActionResult to
decide what to do next.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Decisions — what the LLM asked for, after parsing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision(ABC):
    """Base class for a parsed LLM decision."""
    reason: str


@dataclass(frozen=True)
class ToolDecision(Decision):
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionDecision(Decision):
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FinalDecision(Decision):
    answer: str = ""


# ---------------------------------------------------------------------------
# Results — what execution produced
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolResult:
    success: bool
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_observation(self) -> str:
        """Render this result as text the LLM will see in the next turn."""
        if self.success:
            return str(self.output)
        return f"ERROR: {self.error}"


@dataclass(frozen=True)
class ActionResult:
    success: bool
    message: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_observation(self) -> str:
        if self.success:
            return self.message
        return f"ERROR: {self.error}"
