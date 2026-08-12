"""LoopDetector — equivalence rule, stated explicitly rather than left implicit:

Two steps are considered "the same" if they have the same (kind, name,
sorted-json-args) tuple — i.e. the same tool/action invoked with
identical arguments. This is intentionally strict (not semantic/fuzzy):
false negatives (missing a "morally the same" loop with slightly
different args) are cheaper than false positives (aborting a run that
was making real progress). If you find the agent looping with trivially
varied arguments, tighten this by normalizing arguments before hashing
rather than by fuzzy-matching.

A loop is flagged when the same (kind, name, args) tuple appears
`loop_repeat_threshold` times within the last `loop_window` steps.
"""

from __future__ import annotations

import json
from collections import Counter

from react.models import ActionDecision, Decision, ToolDecision


def signature(decision: Decision) -> tuple[str, str, str] | None:
    if isinstance(decision, ToolDecision):
        return ("tool", decision.name, json.dumps(decision.arguments, sort_keys=True))
    if isinstance(decision, ActionDecision):
        return ("action", decision.name, json.dumps(decision.arguments, sort_keys=True))
    return None  # FinalDecision ends the run; nothing to detect


class LoopDetector:
    def __init__(self, window: int, repeat_threshold: int) -> None:
        self._window = window
        self._threshold = repeat_threshold

    def record_and_check(self, visited: list[tuple[str, str, str]], decision: Decision) -> bool:
        """Append this decision's signature to `visited` (mutates it) and
        return True if a loop is now detected.
        """
        sig = signature(decision)
        if sig is None:
            return False
        visited.append(sig)

        recent = visited[-self._window:]
        counts = Counter(recent)
        return counts[sig] >= self._threshold
