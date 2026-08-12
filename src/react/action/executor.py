from __future__ import annotations

from react.action.registry import ActionRegistry
from react.models import ActionDecision, ActionResult
from react.state import AgentState


class ActionExecutor:
    def __init__(self, registry: ActionRegistry) -> None:
        self._registry = registry

    async def execute(self, decision: ActionDecision, state: AgentState) -> ActionResult:
        action = self._registry.get(decision.name)  # raises UnknownActionError, caller handles
        try:
            return await action.execute(state, **decision.arguments)
        except TypeError as e:
            return ActionResult(success=False, error=f"Bad arguments for '{decision.name}': {e}")
        except Exception as e:  # noqa: BLE001
            return ActionResult(success=False, error=f"Action '{decision.name}' raised: {e}")
