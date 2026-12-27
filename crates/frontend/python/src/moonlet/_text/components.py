"""What text is made of. It stays a tree of components until `render` writes it.

`concat` and `join` are for what stands in a line. `Section`, `Rows`, `Hanging` and `Document` are for lines: they say what
belongs together, and `render` alone knows how far that is indented.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

# `_source` reads models, which needs a newer Python than recording a program
if TYPE_CHECKING:
    from .._source import File


class Inline:
    """A component that stands in a line."""


type Text = str | Inline


@dataclass(frozen=True)
class Concat(Inline):
    parts: tuple[Text, ...]


@dataclass(frozen=True)
class Join(Inline):
    by: str
    parts: tuple[Text, ...]


@dataclass(frozen=True)
class Mark(Inline):
    """Text that was written because of a part of a Python file."""

    file: File
    node: ast.AST
    text: Text


def concat(*parts: Text) -> Text:
    return Concat(parts)


def join(by: str, parts: Iterable[Text]) -> Text:
    return Join(by, tuple(parts))


# ---------------- names that are known at the end ----------------


@dataclass(frozen=True)
class UpTo:
    """The size of an axis that differs from run to run: at least 1, and at most `max`. It is found in the inputs when the
    program starts, and does not change until it ends. `Model(f, {"tok": UpTo(4096)})` writes it as `dim tok:..4096`."""

    max: int


@dataclass(eq=False)
class Axis(Inline):
    """An axis of the whole model. Two are the same only if they are the same object."""

    name: str
    size: int | UpTo | None = None


@dataclass(eq=False)
class Function:
    """A function of the text. It uses the names of the axes of its first call."""

    name: str
    inputs: tuple[Text, ...]
    tail: Text
    """What stands after the inputs: the shape of the result."""
    lines: tuple[Text, ...]
    axes: tuple[Axis, ...]
    used: set[str]
    """The names of axes in this function, and in the functions that it calls."""


@dataclass(frozen=True)
class Call(Inline):
    """The name of a function that is called. `axes` are its axes, as they are called here."""

    function: Function
    axes: tuple[Axis, ...]

    def renamed(self) -> dict[str, str]:
        """The axes of the function that have another name here."""
        f = self.function
        names = {a.name: b.name for a, b in zip(f.axes, self.axes, strict=True) if a.name != b.name}
        # `ffn=wide`, and `f` uses the name `wide` for another axis: `wide=wide` says that this one is the `wide` of here
        names |= {b: b for b in list(names.values()) if b in f.used and b not in names}
        return names


@dataclass(frozen=True)
class Renamed(Inline):
    """The `ffn=wide` at the end of a call."""

    call: Call


# ---------------- lines ----------------


@dataclass(frozen=True)
class Hanging:
    """`start`, the parts with commas, and `end` in one line. If that is too long, each part has a line of its own."""

    start: str
    parts: tuple[Text, ...]
    end: Text


@dataclass(frozen=True)
class Rows:
    """A line for each row. The cells of a column begin at the same place."""

    by: str
    rows: tuple[tuple[Text, ...], ...]


@dataclass(frozen=True)
class Section:
    """A line, and what is indented below it."""

    head: Block
    body: tuple[Block, ...] = ()


@dataclass(frozen=True)
class Document:
    """Sections with an empty line between them."""

    sections: tuple[Block, ...]


type Block = Text | Hanging | Rows | Section | Document
"""One line or more."""


# ---------------- looking into text ----------------


@dataclass(frozen=True)
class End:
    mark: Mark


type Piece = str | Axis | Call | Renamed | Mark | End


def pieces(*texts: Text) -> Iterator[Piece]:
    """Text without its structure. A mark comes before what is in it, and its `End` after that."""
    # a list and not recursion, so that a deep formula is no problem
    todo: list[Text | End] = [*reversed(texts)]
    while todo:
        match todo.pop():
            case Concat(parts=parts):
                todo += reversed(parts)
            case Join(by=by, parts=parts):
                for i, p in enumerate(reversed(parts)):
                    todo += (by, p) if i else (p,)
            case Mark(text=t) as m:
                yield m
                todo += (End(m), t)
            case p:
                yield p  # ty: ignore[invalid-yield]


def key(*texts: Text) -> tuple[tuple, tuple[Axis, ...]]:
    """The text without the names of its axes, and the axes in the order in which they occur."""
    axes: dict[Axis, int] = {}
    out: list = []

    def number(a: Axis) -> int:
        return axes.setdefault(a, len(axes))

    for p in pieces(*(concat(t, "\n") for t in texts)):
        match p:
            case str():
                # "a" "b" and "ab" are the same text
                if out and isinstance(out[-1], str):
                    out[-1] += p
                else:
                    out.append(p)
            case Axis():
                out.append(number(p))
            case Call():
                out.append((id(p.function), *map(number, p.axes)))
    return tuple(out), tuple(axes)


def axes_in(*texts: Text) -> set[Axis]:
    out: set[Axis] = set()
    for p in pieces(*texts):
        match p:
            case Axis():
                out.add(p)
            case Call():
                out |= {*p.axes}
    return out


def below(*texts: Text) -> set[str]:
    """The names of axes in the functions that are called."""
    return {n for p in pieces(*texts) if isinstance(p, Call) for n in p.function.used}
