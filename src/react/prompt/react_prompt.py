"""Prompt construction. Kept as plain string templates — no templating engine
needed for something this size, and it's easier to eyeball for prompt bugs.
"""

from __future__ import annotations

from react.action.registry import ActionRegistry
from react.state import AgentState
from react.tool.registry import ToolRegistry

_SYSTEM_TEMPLATE = """You are a ReAct agent. You reason step by step and choose \
exactly one of three things to do next: call a tool, take an action, or give \
a final answer.

You must respond with ONLY a single JSON object. No text before or after it. \
No markdown code fences. No explanation outside the JSON.

The JSON object must have this shape:

{{"reason": "<why you're doing this>", "type": "tool" | "action" | "final", ...}}

If type is "tool":
{{"reason": "...", "type": "tool", "name": "<tool name>", "arguments": {{...}}}}

If type is "action":
{{"reason": "...", "type": "action", "name": "<action name>", "arguments": {{...}}}}

If type is "final":
{{"reason": "...", "type": "final", "answer": "<your final answer to the user>"}}

Available tools:
{tools}

Available actions:
{actions}

Rules:
- Only ever emit ONE JSON object per response.
- Never invent a tool or action name that isn't listed above.
- Every "New user message" is a fresh request from the user. Treat it as \
the current task, NOT a continuation of an older one.
- Never repeat or restate an answer you already gave. If a new message is \
unrelated to your last answer, ignore your last answer and answer the new \
message.
- If a tool or action returns an error, read it and decide whether to retry \
with different arguments, try something else, or give a final answer \
explaining you couldn't complete the task.
- Give a "final" answer as soon as you have enough information for the \
current message. Don't call extra tools "just in case".
- If you need the user to provide missing information, use the "ask_user" \
action instead of guessing.
- Never call the same tool or action twice with identical arguments.
"""


def build_system_prompt(
    tool_registry: ToolRegistry,
    action_registry: ActionRegistry,
    override: str | None = None,
) -> str:
    if override:
        return override
    return _SYSTEM_TEMPLATE.format(
        tools=tool_registry.describe_for_prompt(),
        actions=action_registry.describe_for_prompt(),
    )


def build_user_turn(state: AgentState) -> str:
    """Render the session so each user message reads as a fresh request."""
    dialogue = state.dialogue_as_text()
    trace = state.history_as_text()

    parts: list[str] = []
    if dialogue:
        parts.append(f"Previous conversation:\n{dialogue}")
    if trace:
        parts.append(f"Current task progress:\n{trace}")

    if not parts:
        return f"New user message: {state.query}"
    return f"{chr(10).join(parts)}\n\nNew user message: {state.query}"
