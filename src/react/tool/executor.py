from __future__ import annotations

from react.models import ToolDecision, ToolResult
from react.tool.registry import ToolRegistry


class ToolExecutor:
    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    async def execute(self, decision: ToolDecision) -> ToolResult:
        tool = self._registry.get(decision.name)  # raises UnknownToolError, caller handles
        try:
            return await tool.execute(**decision.arguments)
        except TypeError as e:
            # most commonly: wrong/missing arguments from the LLM
            return ToolResult(success=False, error=f"Bad arguments for '{decision.name}': {e}")
        except Exception as e:  # noqa: BLE001 — deliberately broad, converted to a Result
            return ToolResult(success=False, error=f"Tool '{decision.name}' raised: {e}")
