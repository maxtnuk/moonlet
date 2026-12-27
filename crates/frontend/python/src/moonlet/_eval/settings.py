"""Computing with settings, the only thing that is computed."""

import ast
import dataclasses
import enum
import operator
from collections.abc import Callable
from types import FunctionType, ModuleType
from typing import Any

from .. import ops
from .._tensor import Operation
from ..weights import Params

BUILTINS = (abs, all, any, bool, enumerate, float, int, len, list, max, min, range, reversed, round, sum, tuple, zip)

OPS: dict[str, FunctionType] = {name: getattr(ops, name) for name in ops.__all__ if name != "op"}
"""The operations of `moonlet.ops`."""


BINARY: dict[type[ast.operator], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.MatMult: operator.matmul,
}


UNARY: dict[type[ast.unaryop], Callable[..., Any]] = {
    ast.Not: operator.not_,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}


COMPARE: dict[type[ast.cmpop], Callable[..., Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def fixed(v: Any) -> bool:
    """Can this never change? Only then may a function use it from outside without getting it as an argument."""
    if (
        v is None
        or isinstance(v, (int, float, str, bytes, enum.Enum, range, ModuleType, FunctionType, Operation))
        or any(v is b for b in BUILTINS)
    ):
        return True
    if isinstance(v, type):
        return issubclass(v, (enum.Enum, Params))
    if isinstance(v, (tuple, frozenset)):
        return all(map(fixed, v))
    if dataclasses.is_dataclass(v) and type(v).__dataclass_params__.frozen:
        return all(fixed(getattr(v, f.name)) for f in dataclasses.fields(v))
    return False


def huge(op: ast.operator, a: Any, b: Any) -> bool:
    """Would this take all of the memory?"""
    match op:
        case ast.Pow() | ast.LShift():
            return isinstance(a, int) and isinstance(b, int) and a.bit_length() * b > 1 << 16
        case ast.Mult():
            return any(
                isinstance(x, (str, bytes, list, tuple)) and isinstance(n, int) and len(x) * n > 1 << 20 for x, n in ((a, b), (b, a))
            )
    return False
