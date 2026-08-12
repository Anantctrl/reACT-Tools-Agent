"""ReActConfig — every tunable in one place, nothing hardcoded elsewhere."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReActConfig:
    max_llm_calls: int = 15
    max_tool_calls: int = 10

    # Retry behavior
    retry_limit: int = 2               # per single failed step (parse or execution)

    # Loop detection
    enable_loop_detection: bool = True
    loop_window: int = 4               # how many recent steps to compare for repetition
    loop_repeat_threshold: int = 3      # same (name, args) seen this many times => loop
    loop_nudge_limit: int = 2           # nudge the model this many times before hard-stopping

    # Misc
    store_reasoning: bool = True        # keep the model's "reason" field in history
    debug: bool = False

    system_prompt: str | None = None    # if None, prompt/react_prompt.py supplies default
