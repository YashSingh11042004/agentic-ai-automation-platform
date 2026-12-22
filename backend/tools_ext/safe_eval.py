"""Safe arithmetic evaluation built on the ``ast`` module.

Accepted syntax:

* numeric literals (``int`` and ``float``; booleans, strings and ``None`` are rejected);
* binary ``+ - * / // % **`` and unary ``+`` and ``-``;
* parentheses;
* calls to the functions in :data:`FUNCTIONS`, with positional arguments only.

Everything else is rejected before any arithmetic runs. In particular, bare
names (including ``pi``), attribute access, subscripts, comparisons, lambdas,
keyword arguments and calls to any function outside the whitelist raise
:class:`UnsafeExpressionError`. Syntax errors raise :class:`ExpressionSyntaxError`.
Both derive from :class:`SafeEvalError`.

Resource limits keep evaluation cheap: expression length, syntax-node count,
absolute exponent, and the bit length of integer results. The exponent and
bit-length limits stop expressions such as ``9 ** 9 ** 9`` from hanging the process.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

MAX_EXPRESSION_LENGTH = 500
MAX_NODES = 300
MAX_EXPONENT = 100
MAX_RESULT_BITS = 4096


class SafeEvalError(ValueError):
    """Base class for every error raised by :func:`safe_eval`."""


class ExpressionSyntaxError(SafeEvalError):
    """The text is not a valid arithmetic expression."""


class UnsafeExpressionError(SafeEvalError):
    """The expression uses a construct, name or limit that is not allowed."""


@dataclass(frozen=True, slots=True)
class FunctionSpec:
    """A whitelisted function and the number of positional arguments it accepts."""

    func: Callable[..., Any]
    min_args: int
    max_args: int


FUNCTIONS: dict[str, FunctionSpec] = {
    "abs": FunctionSpec(abs, 1, 1),
    "min": FunctionSpec(min, 1, 16),
    "max": FunctionSpec(max, 1, 16),
    "round": FunctionSpec(round, 1, 2),
    "floor": FunctionSpec(math.floor, 1, 1),
    "ceil": FunctionSpec(math.ceil, 1, 1),
    "sqrt": FunctionSpec(math.sqrt, 1, 1),
    "log": FunctionSpec(math.log, 1, 2),
    "exp": FunctionSpec(math.exp, 1, 1),
    "sin": FunctionSpec(math.sin, 1, 1),
    "cos": FunctionSpec(math.cos, 1, 1),
    "tan": FunctionSpec(math.tan, 1, 1),
}

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_ALLOWED_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Call,
    ast.Load,
    ast.Name,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _validate_tree(tree: ast.Expression) -> None:
    """Reject anything outside the grammar before evaluation starts."""
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise UnsafeExpressionError(f"expression is too complex (more than {MAX_NODES} syntax nodes)")
    callee_ids = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if isinstance(node, ast.Attribute):
            raise UnsafeExpressionError("attribute access is not allowed")
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise UnsafeExpressionError(f"only numeric literals are allowed, found {type(value).__name__}")
        elif isinstance(node, ast.Name):
            if id(node) not in callee_ids:
                raise UnsafeExpressionError(f"names are not allowed: '{node.id}'")
        elif isinstance(node, ast.Call):
            _validate_call(node)
        elif not isinstance(node, _ALLOWED_NODE_TYPES):
            raise UnsafeExpressionError(f"unsupported syntax: {type(node).__name__}")


def _validate_call(node: ast.Call) -> None:
    if not isinstance(node.func, ast.Name):
        raise UnsafeExpressionError("only calls to named math functions are allowed")
    name = node.func.id
    spec = FUNCTIONS.get(name)
    if spec is None:
        raise UnsafeExpressionError(f"function '{name}' is not allowed")
    if node.keywords:
        raise UnsafeExpressionError(f"keyword arguments are not allowed in {name}()")
    count = len(node.args)
    if not spec.min_args <= count <= spec.max_args:
        if spec.min_args == spec.max_args:
            expected = f"{spec.min_args}"
        else:
            expected = f"{spec.min_args} to {spec.max_args}"
        raise UnsafeExpressionError(f"{name}() takes {expected} argument(s), got {count}")


def _check_result(value: Any) -> Any:
    if isinstance(value, complex):
        raise SafeEvalError("result is not a real number")
    if isinstance(value, float) and not math.isfinite(value):
        raise SafeEvalError("result is not a finite number")
    if isinstance(value, int) and value.bit_length() > MAX_RESULT_BITS:
        raise UnsafeExpressionError(f"integer result exceeds {MAX_RESULT_BITS} bits")
    return value


class _Evaluator:
    """Walks a validated tree. Only node types accepted by :func:`_validate_tree` reach here."""

    def __init__(self, max_exponent: int) -> None:
        self._max_exponent = max_exponent

    def evaluate(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp):
            operand = self.evaluate(node.operand)
            return _check_result(_UNARY_OPERATORS[type(node.op)](operand))
        if isinstance(node, ast.BinOp):
            left = self.evaluate(node.left)
            right = self.evaluate(node.right)
            return self._binary(type(node.op), left, right)
        if isinstance(node, ast.Call):
            return self._call(node)
        raise UnsafeExpressionError(f"unsupported syntax: {type(node).__name__}")

    def _binary(self, op: type[ast.operator], left: Any, right: Any) -> Any:
        if op is ast.Pow:
            return self._power(left, right)
        if op in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise SafeEvalError("division by zero")
        try:
            result = _BINARY_OPERATORS[op](left, right)
        except OverflowError as exc:
            raise SafeEvalError(f"arithmetic overflow: {exc}") from exc
        return _check_result(result)

    def _power(self, base: Any, exponent: Any) -> Any:
        if abs(exponent) > self._max_exponent:
            raise UnsafeExpressionError(
                f"exponent {exponent} exceeds the limit of {self._max_exponent}"
            )
        if isinstance(base, int) and isinstance(exponent, int) and exponent >= 0 and abs(base) > 1:
            if exponent * math.log2(abs(base)) > MAX_RESULT_BITS:
                raise UnsafeExpressionError(f"integer result would exceed {MAX_RESULT_BITS} bits")
        try:
            result = base ** exponent
        except ZeroDivisionError as exc:
            raise SafeEvalError("division by zero") from exc
        except OverflowError as exc:
            raise SafeEvalError(f"arithmetic overflow: {exc}") from exc
        return _check_result(result)

    def _call(self, node: ast.Call) -> Any:
        name = node.func.id  # type: ignore[attr-defined]  # validated to be an ast.Name
        spec = FUNCTIONS[name]
        arguments = [self.evaluate(argument) for argument in node.args]
        try:
            result = spec.func(*arguments)
        except (ValueError, OverflowError, TypeError) as exc:
            raise SafeEvalError(f"{name}(): {exc}") from exc
        return _check_result(result)


def safe_eval(expression: str, *, max_exponent: int = MAX_EXPONENT) -> int | float:
    """Evaluate an arithmetic expression without executing arbitrary code.

    Args:
        expression: The text to evaluate, for example ``"2 * (3 + sqrt(16))"``.
        max_exponent: Largest absolute exponent allowed for ``**``.

    Returns:
        An ``int`` or ``float``. Integer arithmetic stays exact.

    Raises:
        TypeError: If ``expression`` is not a string.
        ExpressionSyntaxError: For text that does not parse.
        UnsafeExpressionError: For disallowed constructs or exceeded limits.
        SafeEvalError: For runtime problems such as division by zero or overflow.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if isinstance(max_exponent, bool) or not isinstance(max_exponent, int) or max_exponent < 0:
        raise ValueError("max_exponent must be a non-negative integer")
    text = expression.strip()
    if not text:
        raise ExpressionSyntaxError("expression is empty")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise UnsafeExpressionError(f"expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExpressionSyntaxError(f"invalid syntax at column {exc.offset or 0}") from exc
    except (ValueError, RecursionError, MemoryError) as exc:
        raise ExpressionSyntaxError(f"expression cannot be parsed: {type(exc).__name__}") from exc
    _validate_tree(tree)
    return _Evaluator(max_exponent).evaluate(tree.body)
