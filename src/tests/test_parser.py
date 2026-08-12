import pytest

from react.models import ActionDecision, FinalDecision, ToolDecision
from react.parser import parse


def test_clean_json():
    raw = '{"reason": "need to search", "type": "tool", "name": "search", "arguments": {"query": "Tesla"}}'
    outcome = parse(raw)
    assert outcome.ok
    assert isinstance(outcome.decision, ToolDecision)
    assert outcome.decision.name == "search"
    assert outcome.decision.arguments == {"query": "Tesla"}


def test_fenced_json():
    raw = '```json\n{"reason": "r", "type": "final", "answer": "42"}\n```'
    outcome = parse(raw)
    assert outcome.ok
    assert isinstance(outcome.decision, FinalDecision)
    assert outcome.decision.answer == "42"


def test_preamble_and_postamble_text():
    raw = 'Sure, here is my decision:\n{"reason": "r", "type": "action", "name": "reflect", "arguments": {}}\nLet me know if that works.'
    outcome = parse(raw)
    assert outcome.ok
    assert isinstance(outcome.decision, ActionDecision)
    assert outcome.decision.name == "reflect"


def test_trailing_comma_repair():
    raw = '{"reason": "r", "type": "tool", "name": "calculator", "arguments": {"expression": "1+1",},}'
    outcome = parse(raw)
    assert outcome.ok
    assert outcome.decision.name == "calculator"


def test_missing_type_field():
    raw = '{"reason": "r", "name": "search"}'
    outcome = parse(raw)
    assert not outcome.ok
    assert "type" in outcome.error


def test_invalid_type_value():
    raw = '{"reason": "r", "type": "banana"}'
    outcome = parse(raw)
    assert not outcome.ok


def test_no_json_at_all():
    raw = "I think I should search for this but I am not sure how to format it."
    outcome = parse(raw)
    assert not outcome.ok
    assert "No JSON object found" in outcome.error


def test_tool_missing_name():
    raw = '{"reason": "r", "type": "tool", "arguments": {}}'
    outcome = parse(raw)
    assert not outcome.ok
    assert "name" in outcome.error


def test_arguments_must_be_object():
    raw = '{"reason": "r", "type": "tool", "name": "search", "arguments": "query=Tesla"}'
    outcome = parse(raw)
    assert not outcome.ok


def test_final_with_no_answer_defaults_empty():
    raw = '{"reason": "r", "type": "final"}'
    outcome = parse(raw)
    assert outcome.ok
    assert outcome.decision.answer == ""
