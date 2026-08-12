"""A couple of reference tool implementations. Replace/extend as needed."""

from __future__ import annotations

import ast
import operator as op
from typing import Any

from react.models import ToolResult
from react.tool.base import BaseTool

# Safe arithmetic eval — no builtins, no attribute access, whitelisted ops only.
_ALLOWED_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.UAdd: op.pos,
    ast.FloorDiv: op.floordiv,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Evaluate a basic arithmetic expression. No functions, no variables."
    parameters = {"expression": "string, e.g. '2 * (3 + 4)'"}

    async def execute(self, expression: str, **_: Any) -> ToolResult:
        try:
            tree = ast.parse(expression, mode="eval")
            result = _safe_eval(tree.body)
            return ToolResult(success=True, output=result)
        except Exception as e:  # noqa: BLE001
            return ToolResult(success=False, error=f"Could not evaluate '{expression}': {e}")


class EchoTool(BaseTool):
    """Trivial tool for wiring/tests — echoes its input back."""
    name = "echo"
    description = "Echo the given text back. Useful for testing the runtime."
    parameters = {"text": "string"}

    async def execute(self, text: str = "", **_: Any) -> ToolResult:
        return ToolResult(success=True, output=text)
