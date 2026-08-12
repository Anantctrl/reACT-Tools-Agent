from __future__ import annotations

from react.action.base import BaseAction
from react.exceptions import UnknownActionError


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: dict[str, BaseAction] = {}

    def register(self, action: BaseAction) -> None:
        self._actions[action.name] = action

    def get(self, name: str) -> BaseAction:
        try:
            return self._actions[name]
        except KeyError:
            raise UnknownActionError(
                f"No action registered with name '{name}'. "
                f"Available: {sorted(self._actions)}"
            ) from None

    def has(self, name: str) -> bool:
        return name in self._actions

    def all(self) -> list[BaseAction]:
        return list(self._actions.values())

    def describe_for_prompt(self) -> str:
        lines = [f"- {a.name}: {a.description}" for a in self._actions.values()]
        return "\n".join(lines) if lines else "(no actions registered)"
