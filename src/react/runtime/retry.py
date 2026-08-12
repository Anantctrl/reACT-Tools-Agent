"""RetryPolicy — deliberately distinguishes *why* a step failed, because
the right recovery differs:

  - PARSE failure (malformed JSON from the LLM): retry means "call the LLM
    again", usually with the parse error appended to context so it can
    correct itself. This does NOT re-run any tool.

  - EXECUTION failure (a tool/action raised or returned success=False):
    retry means "re-run the same decision" for transient issues (timeout,
    rate limit), OR "let the LLM see the error and decide what to do next"
    for logical issues (bad arguments, tool doesn't apply here). This
    implementation takes the second approach by default, since it's safer
    for a from-scratch runtime — blind re-execution of a tool can have
    side effects (e.g. an API call) that shouldn't fire twice.

Both modes share one counter per *step index* so a step can't retry
forever regardless of which kind of failure it hits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class FailureKind(Enum):
    PARSE = auto()
    EXECUTION = auto()


@dataclass
class RetryPolicy:
    retry_limit: int
    _counts: dict[int, int] = field(default_factory=dict)

    def should_retry(self, step_index: int) -> bool:
        return self._counts.get(step_index, 0) < self.retry_limit

    def record_attempt(self, step_index: int) -> int:
        self._counts[step_index] = self._counts.get(step_index, 0) + 1
        return self._counts[step_index]

    def attempts_used(self, step_index: int) -> int:
        return self._counts.get(step_index, 0)
