"""BaseTool — external capabilities the agent can invoke (search, calculator, etc.)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from react.models import ToolResult


class BaseTool(ABC):
    name: str
    description: str
    # JSON-schema-ish description of expected arguments, used to build the prompt
    parameters: dict[str, Any] = {}

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Run the tool. Must not raise for expected/user-facing failures —
        catch them and return ToolResult(success=False, error=...) instead.
        Let unexpected exceptions propagate; the executor will wrap them.
        """
        raise NotImplementedError
