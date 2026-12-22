"""What the heads of functions and classes say."""

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import FunctionType
from typing import Any

from .files import File


@dataclass(frozen=True)
class Shape:
    """`{tok, hidden}`, or `{hidden, ...}` with any other axes."""

    names: tuple[str, ...]
    open: bool
    node: ast.expr


@dataclass(frozen=True)
class Group:
    """`Mlp[hidden, ffn]`"""

    cls: Class
    names: tuple[str, ...]
    node: ast.expr


@dataclass(frozen=True)
class Layers:
    """`Stack[layer, Block[hidden]]`"""

    axis: str
    group: Group
    node: ast.expr


type Type = Shape | Group | Layers


@dataclass(frozen=True)
class Weight:
    type: Type
    optional: bool
    node: ast.AnnAssign


@dataclass(eq=False)
class Class:
    """A class of weights."""

    name: str
    file: File
    node: ast.ClassDef
    axes: tuple[str, ...]
    weights: dict[str, Weight] = field(default_factory=dict)


@dataclass(frozen=True)
class Param:
    name: str
    node: ast.arg
    type: Type | None
    """`None` for a setting."""
    default: tuple[Any] | None
    keyword_only: bool = False
    positional_only: bool = False


@dataclass(eq=False)
class Def:
    """A function of the model."""

    fn: FunctionType
    file: File
    node: ast.FunctionDef
    axes: Mapping[str, ast.type_param]
    params: list[Param]
    returns: list[Shape] | None
    names: dict[str, Any]
    """What the function uses from the functions around it."""
    good: bool

    @property
    def locals(self) -> set[str]:
        return {*self.fn.__code__.co_varnames, *self.fn.__code__.co_cellvars}
