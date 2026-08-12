"""BaseAction — meta-operations the agent performs on itself (reflect, save memory, ask user, etc.).

These are NOT tools: a tool reaches into the outside world, an action
manages the agent's own reasoning process and gets access to AgentState.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from react.models import ActionResult
from react.state import AgentState


class BaseAction(ABC):
    name: str
    description: str

    @abstractmethod
    async def execute(self, state: AgentState, **kwargs: Any) -> ActionResult:
        """Actions receive state directly, since their entire purpose is to
        read or mutate it (unlike tools, which are stateless w.r.t. the run).
        """
        raise NotImplementedError
