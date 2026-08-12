import pytest

from react.action.builtin import ReflectAction
from react.action.registry import ActionRegistry
from react.agent import ReActAgent
from react.config import ReActConfig
from react.tool.builtin import CalculatorTool, EchoTool
from react.tool.registry import ToolRegistry


def make_registries():
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    tools.register(EchoTool())
    actions = ActionRegistry()
    actions.register(ReflectAction())
    return tools, actions


class ScriptedLLM:
    """Returns each scripted response in order, one per call. Lets us drive
    the full loop deterministically without a real API.
    """
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.calls = 0

    async def __call__(self, system_prompt: str, user_turn: str) -> str:
        response = self._responses[self.calls]
        self.calls += 1
        return response


@pytest.mark.asyncio
async def test_immediate_final_answer():
    tools, actions = make_registries()
    llm = ScriptedLLM(['{"reason": "easy", "type": "final", "answer": "hello"}'])
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions)
    answer = await agent.run("say hello")
    assert answer == "hello"
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_tool_call_then_final():
    tools, actions = make_registries()
    llm = ScriptedLLM([
        '{"reason": "need to compute", "type": "tool", "name": "calculator", "arguments": {"expression": "2+2"}}',
        '{"reason": "got result", "type": "final", "answer": "The answer is 4"}',
    ])
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions)
    answer = await agent.run("what is 2+2?")
    assert answer == "The answer is 4"
    assert llm.calls == 2


@pytest.mark.asyncio
async def test_unknown_tool_becomes_observation_not_crash():
    tools, actions = make_registries()
    llm = ScriptedLLM([
        '{"reason": "r", "type": "tool", "name": "does_not_exist", "arguments": {}}',
        '{"reason": "recovering", "type": "final", "answer": "gave up gracefully"}',
    ])
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions)
    answer = await agent.run("test")
    assert answer == "gave up gracefully"


@pytest.mark.asyncio
async def test_parse_failure_retries_then_recovers():
    tools, actions = make_registries()
    llm = ScriptedLLM([
        "not json at all",
        '{"reason": "recovered", "type": "final", "answer": "ok now"}',
    ])
    config = ReActConfig(retry_limit=2)
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions, config=config)
    answer = await agent.run("test")
    assert answer == "ok now"
    assert llm.calls == 2


@pytest.mark.asyncio
async def test_parse_failure_exhausts_retries():
    tools, actions = make_registries()
    llm = ScriptedLLM(["garbage"] * 5)
    config = ReActConfig(retry_limit=2)
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions, config=config)
    answer = await agent.run("test")
    assert "parse failures" in answer


@pytest.mark.asyncio
async def test_loop_detection_stops_repeating_tool_calls():
    tools, actions = make_registries()
    repeated = '{"reason": "r", "type": "tool", "name": "echo", "arguments": {"text": "same"}}'
    llm = ScriptedLLM([repeated] * 10)
    config = ReActConfig(loop_window=4, loop_repeat_threshold=3, max_llm_calls=10)
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions, config=config)
    answer = await agent.run("loop please")
    assert "repeating pattern" in answer
    assert llm.calls < 10  # stopped well before exhausting the budget


@pytest.mark.asyncio
async def test_budget_exhaustion_stops_cleanly():
    tools, actions = make_registries()
    # always asks for another tool call, never finalizes
    always_tool = '{"reason": "r", "type": "tool", "name": "echo", "arguments": {"text": "x"}}'
    llm = ScriptedLLM([always_tool] * 20)
    config = ReActConfig(max_llm_calls=3, max_tool_calls=10, enable_loop_detection=False)
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions, config=config)
    answer = await agent.run("never stop")
    assert "budget exhausted" in answer
    assert llm.calls == 3


@pytest.mark.asyncio
async def test_action_execution():
    tools, actions = make_registries()
    llm = ScriptedLLM([
        '{"reason": "thinking", "type": "action", "name": "reflect", "arguments": {"thought": "let me consider"}}',
        '{"reason": "done", "type": "final", "answer": "considered"}',
    ])
    agent = ReActAgent(llm_call=llm, tool_registry=tools, action_registry=actions)
    answer = await agent.run("think about it")
    assert answer == "considered"
