from __future__ import annotations

from react.exceptions import UnknownToolError
from react.tool.base import BaseTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(
                f"No tool registered with name '{name}'. "
                f"Available: {sorted(self._tools)}"
            ) from None

    def has(self, name: str) -> bool:
        return name in self._tools

    def all(self) -> list[BaseTool]:
        return list(self._tools.values())

    def describe_for_prompt(self) -> str:
        """Render registered tools as text for the system prompt."""
        lines = []
        for tool in self._tools.values():
            lines.append(f"- {tool.name}: {tool.description} | parameters: {tool.parameters}")
        return "\n".join(lines) if lines else "(no tools registered)"
