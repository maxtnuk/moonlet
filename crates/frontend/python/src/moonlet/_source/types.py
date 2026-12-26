"""What the heads of functions and classes say."""

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import FunctionType
from typing import Any

from .files import File


@dataclass(frozen=True)
class Stored:
    """`bf16`, or `nvfp4(hidden)` if cells along an axis share a scale."""

    name: str
    along: str | None
    node: ast.expr


@dataclass(frozen=True)
class Shape:
    """`{tok, hidden}`, or `{hidden, ...}` with any other axes."""

    names: tuple[str, ...]
    open: bool
    node: ast.expr
    """The type as it is written, with the element type."""
    stored: Stored | None = None

    @property
    def axes(self) -> list[ast.Name]:
        """Where the axes are named."""
        node = self.node
        while isinstance(node, ast.BinOp):
            node = node.left
        along = self.stored.node.args if self.stored and isinstance(self.stored.node, ast.Call) else []
        return [n for n in [*(node.elts if isinstance(node, ast.Set) else []), *along] if isinstance(n, ast.Name)]


@dataclass(frozen=True)
class Group:
    """`Mlp[hidden, ffn]`"""

    cls: Class
    names: tuple[str, ...]
    node: ast.expr
    stored: Stored | None = None
    """The element type of the weights that do not say their own."""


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
    fn: FunctionType
    file: File
    node: ast.FunctionDef
    axes: Mapping[str, ast.type_param]
    params: list[Param]
    returns: list[Shape] | None
    names: dict[str, Any]
    """What the function uses from the functions around it."""
    good: bool
    empty: bool = False
    """The function has no body, as if it were an operation."""

    def find(self, name: str) -> Any:
        """In the head, a name of a function around it comes first, as in Python."""
        return self.names.get(name, self.fn.__globals__.get(name))

    @property
    def locals(self) -> set[str]:
        return {*self.fn.__code__.co_varnames, *self.fn.__code__.co_cellvars}
