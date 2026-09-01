"""Safe evaluators for the tiny expression DSLs used in ``configs/param_space.yaml``.

Two evaluators, both AST-whitelisted — never ``eval``/``exec`` on arbitrary input:

* :func:`evaluate_bool` — the legality-rule language:
  names, int/str/bool literals, list literals, comparisons
  (``== != < <= > >= in "not in"``), ``and``/``or``/``not``, and the logical
  connective ``implies`` (``a implies b`` ≡ ``(not a) or b``), which is
  lowest-precedence and right-associative.

* :func:`evaluate_number` — the derived-quantity formulas (``check_bits``,
  ``addr_width``, ``stored_width``): names, int literals, ``+ - * // % **``,
  unary minus, and calls to a fixed whitelist of math functions.

Keeping the two rung-fences separate means the boolean language cannot call
functions and the numeric language cannot do comparisons — each stays minimal.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping
from typing import Any

__all__ = ["MATH_FUNCS", "ExprError", "evaluate_bool", "evaluate_number"]


class ExprError(ValueError):
    """Raised on a malformed expression or a disallowed AST node."""


# --------------------------------------------------------------------------- #
# `implies` rewriting (string level, paren/quote-aware, right-associative)
# --------------------------------------------------------------------------- #
_IMPLIES = "implies"


def _is_word_char(c: str) -> bool:
    return c.isalnum() or c == "_"


def _find_top_level_implies(s: str) -> int:
    """Index of the first ``implies`` keyword at bracket-depth 0, outside quotes.

    Returns -1 if there is none.
    """
    depth = 0
    quote = ""
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if quote:
            if c == quote:
                quote = ""
            i += 1
            continue
        if c in "'\"":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif (
            depth == 0
            and c == _IMPLIES[0]
            and s[i : i + len(_IMPLIES)] == _IMPLIES
            and (i == 0 or not _is_word_char(s[i - 1]))
            and (i + len(_IMPLIES) >= n or not _is_word_char(s[i + len(_IMPLIES)]))
        ):
            return i
        i += 1
    return -1


def _rewrite_implies(expr: str) -> str:
    """Rewrite ``L implies R`` into ``((not (L)) or (R))``, right-associative.

    Right-associativity falls out of splitting at the *first* top-level operator
    and recursing on the right-hand side.
    """
    idx = _find_top_level_implies(expr)
    if idx < 0:
        return expr
    left = expr[:idx]
    right = expr[idx + len(_IMPLIES) :]
    return f"((not ({_rewrite_implies(left)})) or ({_rewrite_implies(right)}))"


# --------------------------------------------------------------------------- #
# Boolean evaluator
# --------------------------------------------------------------------------- #
_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: lambda a, b: bool(a == b),
    ast.NotEq: lambda a, b: bool(a != b),
    ast.Lt: lambda a, b: bool(a < b),
    ast.LtE: lambda a, b: bool(a <= b),
    ast.Gt: lambda a, b: bool(a > b),
    ast.GtE: lambda a, b: bool(a >= b),
    ast.In: lambda a, b: bool(a in b),
    ast.NotIn: lambda a, b: bool(a not in b),
}


def evaluate_bool(expr: str, context: Mapping[str, Any]) -> bool:
    """Evaluate a legality-rule expression to ``True``/``False``."""
    try:
        tree = ast.parse(_rewrite_implies(expr), mode="eval")
    except SyntaxError as exc:  # pragma: no cover - malformed YAML expr
        raise ExprError(f"cannot parse rule expression {expr!r}: {exc}") from exc
    return bool(_eval_bool(tree.body, context))


def _eval_bool(node: ast.AST, ctx: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.BoolOp):
        values = node.values
        if isinstance(node.op, ast.And):
            return all(_eval_bool(v, ctx) for v in values)
        if isinstance(node.op, ast.Or):
            return any(_eval_bool(v, ctx) for v in values)
        raise ExprError(f"unsupported boolean operator: {ast.dump(node.op)}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_bool(node.operand, ctx)
    if isinstance(node, ast.Compare):
        left = _eval_bool(node.left, ctx)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                raise ExprError(f"unsupported comparison operator: {type(op).__name__}")
            right = _eval_bool(comparator, ctx)
            if not fn(left, right):
                return False
            left = right
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_bool(e, ctx) for e in node.elts]
    if isinstance(node, ast.Name):
        if node.id not in ctx:
            raise ExprError(f"unknown identifier {node.id!r} in rule expression")
        return ctx[node.id]
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bool, int, str)):
            return node.value
        raise ExprError(f"unsupported constant {node.value!r}")
    raise ExprError(f"disallowed expression node: {type(node).__name__}")


# --------------------------------------------------------------------------- #
# Numeric evaluator (derived-quantity formulas)
# --------------------------------------------------------------------------- #
MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "ceil": math.ceil,
    "floor": math.floor,
    "log2": math.log2,
    "log": math.log,
    "max": max,
    "min": min,
    "pow": pow,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}


def evaluate_number(
    expr: str,
    context: Mapping[str, Any],
    funcs: Mapping[str, Callable[..., Any]] = MATH_FUNCS,
) -> float:
    """Evaluate a derived-quantity formula to a number."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:  # pragma: no cover - malformed YAML formula
        raise ExprError(f"cannot parse formula {expr!r}: {exc}") from exc
    result = _eval_number(tree.body, context, funcs)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ExprError(f"formula {expr!r} did not evaluate to a number")
    return result


def _eval_number(
    node: ast.AST, ctx: Mapping[str, Any], funcs: Mapping[str, Callable[..., Any]]
) -> Any:
    if isinstance(node, ast.BinOp):
        fn = _BIN_OPS.get(type(node.op))
        if fn is None:
            raise ExprError(f"unsupported arithmetic operator: {type(node.op).__name__}")
        return fn(_eval_number(node.left, ctx, funcs), _eval_number(node.right, ctx, funcs))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_number(node.operand, ctx, funcs)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in funcs:
            raise ExprError("only whitelisted math functions may be called in a formula")
        if node.keywords:
            raise ExprError("keyword arguments are not allowed in a formula")
        args = [_eval_number(a, ctx, funcs) for a in node.args]
        return funcs[node.func.id](*args)
    if isinstance(node, ast.Name):
        if node.id not in ctx:
            raise ExprError(f"unknown identifier {node.id!r} in formula")
        return ctx[node.id]
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ExprError(f"unsupported numeric constant {node.value!r}")
    raise ExprError(f"disallowed formula node: {type(node).__name__}")
