"""Toy ReAct agent loop built without external dependencies.

The agent follows a simple Reason -> Action -> Observation loop:
1. Ask the LLM for either a final answer or an action.
2. If an action is requested, look up the named tool and execute it.
3. Format the tool output into an observation string and feed it back into the
  next turn so the model can continue reasoning.
4. Stop once the model returns a final answer or the turn budget is exhausted.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from src.api import request as api_request
except ImportError:
    script_root = Path(__file__).resolve().parents[1]
    if str(script_root) not in sys.path:
        sys.path.insert(0, str(script_root))
    try:
        from api import request as api_request
    except ImportError:
        if str(script_root.parent) not in sys.path:
            sys.path.insert(0, str(script_root.parent))
        from src.api import request as api_request


class ToolRegistry:
   """Minimal tool registry for registering callable tools."""

   def __init__(self) -> None:
       self._tools: Dict[str, Callable[..., Any]] = {}
       self._descriptions: Dict[str, str] = {}

   def register(self, name: str, func: Callable[..., Any], description: str = "") -> None:
       if not isinstance(name, str) or not name.strip():
           raise ValueError("tool name must be a non-empty string")
       normalized_name = name.strip()
       self._tools[normalized_name] = func
       self._descriptions[normalized_name] = description

   def get(self, name: str) -> Optional[Callable[..., Any]]:
       return self._tools.get(name)

   def available_tools(self) -> List[Dict[str, str]]:
       return [
           {"name": name, "description": self._descriptions.get(name, "")}
           for name in sorted(self._tools)
       ]


def create_empty_tool_registry() -> ToolRegistry:
   """Create an empty tool registry."""
   return ToolRegistry()


class ReActAgent:
   """A small ReAct-style loop that uses the Groq request layer."""

   def __init__(
       self,
       tools: Optional[ToolRegistry] = None,
       max_turns: int = 5,
       llm_caller: Optional[Callable[[str], str]] = None,
   ) -> None:
       self.tools = tools or create_empty_tool_registry()
       self.max_turns = max_turns
       self.llm_caller = llm_caller or self._default_llm_caller
       self.steps: List[Dict[str, str]] = []
       self.last_observation: Optional[str] = None
       self.memory = api_request.memory

   def run(self, user_input: str) -> str:
       if not isinstance(user_input, str) or not user_input.strip():
           raise ValueError("user_input must be a non-empty string")

       for turn in range(self.max_turns):
           prompt = self._build_prompt(user_input)
           response = self.llm_caller(prompt).strip()
           if not response:
               return self._fallback_message()

           action = self._parse_response(response)
           if action["type"] == "final":
               return action["content"]

           tool_name = action["tool_name"]
           if not tool_name:
               return self._fallback_message()

           action_summary = self._format_action(tool_name, action["arguments"])
           self.steps.append({
               "role": "assistant_steps",
               "type": "ACTION",
               "CONTEXT": tool_name,
               "content": action_summary,
           })
           self._record_memory_step("action", tool_name, action_summary)

           result = self._execute_tool(tool_name, action["arguments"])
           observation = self._format_observation(tool_name, result)
           self.steps.append({
               "role": "assistant_steps",
               "type": "observation",
               "CONTEXT": tool_name,
               "content": observation,
           })
           self.last_observation = observation
           self._record_memory_step("observation", tool_name, observation)

           if self._is_repeated_error(tool_name, observation):
               return self._fallback_message()

       return self._fallback_message()

   def _default_llm_caller(self, prompt: str) -> str:
       response = api_request.call_groq(prompt)
       return response["content"]

   def _build_prompt(self, user_input: str) -> str:
       tool_lines = "\n".join(
           f"- {tool['name']}: {tool['description'] or 'No description provided.'}"
           for tool in self.tools.available_tools()
       ) or "- None"

       steps_block = "\n".join(
           f"{step['type']}::{step['CONTEXT']}::{step['content']}" for step in self.steps
       ) or "None"

       return (
           "You are a toy ReAct agent. Reply in one of these formats only:\n"
           "- FINAL: <answer>\n"
           "- ACTION: <tool_name>(arg1, arg2=val)\n\n"
           "Rules:\n"
           "1. If you can answer directly, use FINAL.\n"
           "2. If you need a tool, use ACTION with the tool's exact registered name.\n"
           "3. Keep the answer concise and use the observation history when needed.\n\n"
           f"Available tools:\n{tool_lines}\n\n"
           f"User request:\n{user_input}\n\n"
           f"Observation history:\n{steps_block}\n"
       )

   def _parse_response(self, response: str) -> Dict[str, Any]:
       normalized = response.strip()
       if not normalized:
           return {"type": "final", "content": ""}

       upper = normalized.upper()
       if upper.startswith("FINAL:"):
           return {"type": "final", "content": normalized.split(":", 1)[1].strip()}

       if upper.startswith("ACTION:"):
           action_text = normalized.split(":", 1)[1].strip()
           match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$", action_text, re.IGNORECASE | re.DOTALL)
           if match:
               return {
                   "type": "action",
                   "tool_name": match.group(1),
                   "arguments": self._parse_arguments(match.group(2)),
               }

       return {"type": "final", "content": normalized}

   def _parse_arguments(self, arg_text: str) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
       if not arg_text.strip():
           return (), {}

       if arg_text.strip().startswith("{"):
           try:
               payload = json.loads(arg_text)
           except json.JSONDecodeError:
               return (), {"raw": arg_text.strip()}
           if isinstance(payload, dict):
               return (), payload
           return (payload,), {}

       parts = [part.strip() for part in re.split(r",\s*(?![^\(\[]*[\]\)])", arg_text)]
       positional: List[Any] = []
       keyword_arguments: Dict[str, Any] = {}
       for part in parts:
           if not part:
               continue
           if "=" in part:
               key, value = part.split("=", 1)
               keyword_arguments[key.strip()] = self._coerce_literal(value.strip())
           else:
               positional.append(self._coerce_literal(part))
       return tuple(positional), keyword_arguments

   def _coerce_literal(self, value: str) -> Any:
       if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
           return value[1:-1]
       if value.lower() in {"true", "false"}:
           return value.lower() == "true"
       if value.lower() in {"null", "none"}:
           return None
       try:
           return int(value)
       except ValueError:
           try:
               return float(value)
           except ValueError:
               return value

   def _execute_tool(self, tool_name: str, arguments: Tuple[Tuple[Any, ...], Dict[str, Any]]) -> str:
       positional, keyword_arguments = arguments
       tool = self.tools.get(tool_name)
       if tool is None:
           return f"Tool '{tool_name}' is not registered."

       try:
           result = tool(*positional, **keyword_arguments)
       except TypeError as exc:
           return f"Tool '{tool_name}' failed with a TypeError: {exc}"
       except Exception as exc:  # pragma: no cover - defensive path
           return f"Tool '{tool_name}' failed: {exc}"

       if isinstance(result, (dict, list, tuple, set)):
           return json.dumps(result, indent=2, ensure_ascii=False)
       return str(result)

   def _format_action(self, tool_name: str, arguments: Tuple[Tuple[Any, ...], Dict[str, Any]]) -> str:
       positional, keyword_arguments = arguments
       if positional and keyword_arguments:
           args_preview = ", ".join(repr(item) for item in positional) + ", " + ", ".join(f"{key}={value!r}" for key, value in keyword_arguments.items())
       elif positional:
           args_preview = ", ".join(repr(item) for item in positional)
       elif keyword_arguments:
           args_preview = ", ".join(f"{key}={value!r}" for key, value in keyword_arguments.items())
       else:
           args_preview = ""
       return f"Invoked tool '{tool_name}'" + (f" with arguments {args_preview}" if args_preview else "")

   def _record_memory_step(self, step_type: str, tool_name: str, content: str) -> None:
       payload = {
           "type": step_type,
           "tool_name": tool_name,
           "content": content,
       }
       self.memory.add_user_message(json.dumps(payload, ensure_ascii=False))

   def _format_observation(self, tool_name: str, tool_output: str) -> str:
       return (
           f"Tool '{tool_name}' returned: {tool_output}"
       )

   def _is_repeated_error(self, tool_name: str, observation: str) -> bool:
       if not self.last_observation:
           return False
       return tool_name in observation and "not registered" in observation.lower() and self.last_observation == observation

   def _fallback_message(self) -> str:
       return "I ran into a issue. Please rephrase the request or try again."


def _build_default_tool_registry() -> ToolRegistry:
   registry = create_empty_tool_registry()
   registry.register("echo", lambda text: text, "Return the input text unchanged.")
   registry.register("length", lambda text: f"Length: {len(text)}", "Return the length of the input text.")
   registry.register("reverse", lambda text: text[::-1], "Return the input text reversed.")
   return registry


def main() -> None:
   registry = _build_default_tool_registry()
   agent = ReActAgent(tools=registry, max_turns=5)

   print("Welcome to the ReAct chat. Type a request, or press Enter to quit.")
   while True:
       try:
           user_input = input("You: ").strip()
       except (KeyboardInterrupt, EOFError):
           print("\nGoodbye.")
           break

       if not user_input:
           print("Goodbye.")
           break

       result = agent.run(user_input)
       print("Assistant:", result)
       print("---")


if __name__ == "__main__":
   main()
