"""ReActAgent — the orchestration loop. Deliberately thin: reasoning never
executes anything, it only decides. Everything else is delegated.

If this file starts growing past ~150-200 lines, something belongs in a
dedicated component instead (that's the rule this codebase was built to).
"""

from __future__ import annotations

import json
from typing import Awaitable, Callable

from react.action.executor import ActionExecutor
from react.action.registry import ActionRegistry
from react.config import ReActConfig
from react.exceptions import (
    ActionExecutionError,
    BudgetExceededError,
    UnknownActionError,
    UnknownToolError,
)
from react.models import ActionDecision, FinalDecision, ToolDecision
from react.parser import parse
from react.prompt.react_prompt import build_system_prompt, build_user_turn
from react.runtime.loop_detector import LoopDetector, signature
from react.runtime.retry import RetryPolicy
from react.state import AgentState
from react.tool.executor import ToolExecutor
from react.tool.registry import ToolRegistry

# call_groq(system_prompt, user_turn) -> str, or your own LLM call signature.
LLMCallable = Callable[[str, str], Awaitable[str]]


class ReActAgent:
    def __init__(
        self,
        llm_call: LLMCallable,
        tool_registry: ToolRegistry,
        action_registry: ActionRegistry,
        config: ReActConfig | None = None,
    ) -> None:
        self._llm_call = llm_call
        self._tools = tool_registry
        self._actions = action_registry
        self._config = config or ReActConfig()
        self._tool_executor = ToolExecutor(tool_registry)
        self._action_executor = ActionExecutor(action_registry)
        self._loop_detector = LoopDetector(
            window=self._config.loop_window,
            repeat_threshold=self._config.loop_repeat_threshold,
        )
        # Persistent session state: kept across run() calls so a chat session
        # continues instead of ending after a single query.
        self._state: AgentState | None = None
        self._loop_nudges = 0

    async def run(self, query: str) -> str:
        self._loop_nudges = 0
        if self._state is None:
            self._state = AgentState(query=query, config=self._config)
        else:
            # Continue the session: keep conversation history, scratch memory,
            # but start a fresh turn (reset budget counters + loop tracking).
            self._state.query = query
            self._state.finished = False
            self._state.answer = None
            self._state.llm_calls = 0
            self._state.tool_calls = 0
            self._state.visited.clear()

        system_prompt = build_system_prompt(self._tools, self._actions, self._config.system_prompt)
        return await self._run_loop(system_prompt)

    async def _run_loop(self, system_prompt: str) -> str:
        state = self._state
        if state is None:
            raise RuntimeError("Agent state was not initialized before running the loop.")
        retry = RetryPolicy(retry_limit=self._config.retry_limit)

        # Tracks retries for the step currently "in progress" — i.e. the one
        # at index len(state.steps) that hasn't successfully recorded yet.
        # This must NOT be recomputed from len(state.steps) inside the loop:
        # a parse failure still calls state.record(), which advances
        # len(state.steps), so a len()-derived key would never repeat and
        # retry_limit would never actually bind. Fixed here instead, and
        # only advanced once a step successfully resolves to a decision.
        pending_step_index = len(state.steps)

        while state.can_continue():
            user_turn = build_user_turn(state)

            try:
                state.consume_llm()
                raw_response = await self._llm_call(system_prompt, user_turn)
            except BudgetExceededError:
                return self._budget_exhausted_answer(state)

            outcome = parse(raw_response)

            if not outcome.ok:
                if retry.should_retry(pending_step_index):
                    retry.record_attempt(pending_step_index)
                    state.record(
                        decision=FinalDecision(reason="(parse failure)", answer=""),
                        result=None,
                        observation=f"Your last response could not be parsed: {outcome.error}. "
                                    f"Respond again with ONLY a single valid JSON object.",
                    )
                    continue
                return f"Agent stopped: repeated parse failures ({outcome.error})"

            decision = outcome.decision
            pending_step_index = len(state.steps) + 1  # this step is about to resolve

            if isinstance(decision, FinalDecision):
                state.record(
                    decision=decision,
                    result=None,
                    observation=decision.answer,
                )
                state.finish(decision.answer)
                return decision.answer

            if self._config.enable_loop_detection and self._loop_detector.record_and_check(
                state.visited, decision
            ):
                if self._loop_nudges >= self._config.loop_nudge_limit:
                    return self._loop_detected_answer(state, decision)
                self._loop_nudges += 1
                state.record(
                    decision=decision,
                    result=None,
                    observation=(
                        f"You keep making the same call "
                        f"({getattr(decision, 'name', '?')}) with identical "
                        f"arguments. Stop repeating it. Answer the user's "
                        f"message with a 'final' decision now."
                    ),
                )
                continue

            observation, result = await self._execute(decision, state)
            state.record(decision=decision, result=result, observation=observation)

        return self._budget_exhausted_answer(state)

    @staticmethod
    def _is_duplicate(decision, state: AgentState) -> bool:
        """True if this call is identical to the immediately preceding step."""
        if not state.steps:
            return False
        prev = signature(state.steps[-1].decision)
        if prev is None:
            return False
        return prev == signature(decision)

    async def _execute(self, decision, state: AgentState):
        if self._is_duplicate(decision, state):
            from react.models import ActionResult, ToolResult

            if isinstance(decision, ToolDecision):
                result = ToolResult(
                    success=False,
                    error=(
                        "Duplicate call with identical arguments to the "
                        "previous step. The result is already in context — "
                        "use it or emit a final decision."
                    ),
                )
                return result.as_observation(), result
            if isinstance(decision, ActionDecision):
                result = ActionResult(
                    success=False,
                    error=(
                        "Duplicate call with identical arguments to the "
                        "previous step. The result is already in context — "
                        "use it or emit a final decision."
                    ),
                )
                return result.as_observation(), result

        if isinstance(decision, ToolDecision):
            try:
                state.consume_tool()
                result = await self._tool_executor.execute(decision)
                return self._format_observation(decision, result), result
            except (UnknownToolError, BudgetExceededError) as e:
                from react.models import ToolResult
                result = ToolResult(success=False, error=str(e))
                return self._format_observation(decision, result), result

        if isinstance(decision, ActionDecision):
            try:
                result = await self._action_executor.execute(decision, state)
                return self._format_observation(decision, result), result
            except (UnknownActionError, ActionExecutionError) as e:
                from react.models import ActionResult
                result = ActionResult(success=False, error=str(e))
                return self._format_observation(decision, result), result

        raise TypeError(f"Unhandled decision type: {type(decision)}")

    @staticmethod
    def _format_observation(decision, result) -> str:
        """Render a result with the call that produced it, e.g. calculator({...}) -> 108."""
        args = json.dumps(decision.arguments, sort_keys=True)
        return f"{decision.name}({args}) -> {result.as_observation()}"

    @staticmethod
    def _budget_exhausted_answer(state: AgentState) -> str:
        if state.steps:
            last = state.steps[-1].observation
            return (
                f"Agent stopped: budget exhausted (llm_calls={state.llm_calls}, "
                f"tool_calls={state.tool_calls}). Last observation: {last}"
            )
        return "Agent stopped: budget exhausted before any steps completed."

    @staticmethod
    def _loop_detected_answer(state: AgentState, decision) -> str:
        return (
            f"Agent stopped: detected a repeating pattern ({getattr(decision, 'name', '?')} "
            f"called with the same arguments {state.config.loop_repeat_threshold} times)."
        )
