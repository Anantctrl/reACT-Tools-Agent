"""Exceptions for the ReAct runtime.

Kept flat and specific on purpose: the agent loop and executors catch
these by type to decide whether a failure is recoverable (feed an
observation back to the LLM) or fatal (stop the loop).
"""

from __future__ import annotations


class ReActError(Exception):
    """Base class for all runtime errors."""


class UnknownToolError(ReActError):
    """Raised when a ToolDecision names a tool that isn't registered."""


class UnknownActionError(ReActError):
    """Raised when an ActionDecision names an action that isn't registered."""


class ActionExecutionError(ReActError):
    """Raised when an action's execute() raises. Recoverable by default."""


class BudgetExceededError(ReActError):
    """Raised when the agent would exceed its LLM or tool call budget.

    Fatal: the loop should stop and return whatever answer it has,
    or a budget-exhausted message.
    """
