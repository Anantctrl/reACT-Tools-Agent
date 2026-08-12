"""Parser — turns raw LLM text into a Decision.

This is the highest-risk component in the runtime. Groq-served models
(and LLMs generally) will occasionally:
  - wrap JSON in ```json fences
  - add a sentence of preamble ("Here's my decision:") before the JSON
  - add trailing commentary after it
  - use single quotes or trailing commas
  - emit multiple JSON-looking blocks

`parse()` never raises on malformed input — it always returns a
ParseOutcome, and the agent loop decides what to do with a failure
(usually: feed the error back to the model as an observation and
let it retry, bounded by config.retry_limit).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from react.models import ActionDecision, Decision, FinalDecision, ToolDecision

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BRACE_SPAN_RE = re.compile(r"\{.*\}", re.DOTALL)

_VALID_TYPES = {"tool", "action", "final"}


@dataclass(frozen=True)
class ParseOutcome:
    decision: Decision | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.decision is not None


def _extract_candidate(raw: str) -> str | None:
    """Pull the most likely JSON substring out of a noisy LLM response."""
    raw = raw.strip()
    if not raw:
        return None

    # 1. Prefer a fenced code block if present.
    fenced = _FENCE_RE.search(raw)
    if fenced:
        candidate = fenced.group(1).strip()
        if candidate:
            return candidate

    # 2. Otherwise, if the whole thing already looks like bare JSON, use it.
    if raw.startswith("{") and raw.endswith("}"):
        return raw

    # 3. Otherwise, grab the largest {...} span — handles preamble/postamble text.
    span = _BRACE_SPAN_RE.search(raw)
    if span:
        return span.group(0)

    return None


def _repair_common_issues(candidate: str) -> str:
    """Fix the handful of malformations that show up constantly in practice."""
    # trailing commas before a closing brace/bracket: {"a": 1,} -> {"a": 1}
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    return candidate


def _try_json_loads(candidate: str) -> tuple[dict | None, str | None]:
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as e:
        repaired = _repair_common_issues(candidate)
        if repaired != candidate:
            try:
                return json.loads(repaired), None
            except json.JSONDecodeError as e2:
                return None, f"JSON decode failed after repair: {e2}"
        return None, f"JSON decode failed: {e}"


def _build_decision(payload: dict) -> ParseOutcome:
    decision_type = payload.get("type")
    reason = payload.get("reason", "")

    if decision_type not in _VALID_TYPES:
        return ParseOutcome(
            decision=None,
            error=(
                f"Invalid or missing 'type' field: {decision_type!r}. "
                f"Must be one of {sorted(_VALID_TYPES)}."
            ),
        )

    if decision_type == "tool":
        name = payload.get("name")
        if not name:
            return ParseOutcome(decision=None, error="Tool decision missing 'name'.")
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, dict):
            return ParseOutcome(decision=None, error="'arguments' must be an object.")
        return ParseOutcome(ToolDecision(reason=reason, name=name, arguments=arguments))

    if decision_type == "action":
        name = payload.get("name")
        if not name:
            return ParseOutcome(decision=None, error="Action decision missing 'name'.")
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, dict):
            return ParseOutcome(decision=None, error="'arguments' must be an object.")
        return ParseOutcome(ActionDecision(reason=reason, name=name, arguments=arguments))

    # final
    answer = payload.get("answer", "")
    return ParseOutcome(FinalDecision(reason=reason, answer=answer))


def parse(raw_response: str) -> ParseOutcome:
    """Parse raw LLM text into a Decision. Never raises."""
    candidate = _extract_candidate(raw_response)
    if candidate is None:
        return ParseOutcome(
            decision=None,
            error="No JSON object found in response. Respond with a single JSON object only.",
        )

    payload, err = _try_json_loads(candidate)
    if payload is None:
        return ParseOutcome(decision=None, error=err)

    if not isinstance(payload, dict):
        return ParseOutcome(decision=None, error="Top-level JSON must be an object.")

    return _build_decision(payload)
