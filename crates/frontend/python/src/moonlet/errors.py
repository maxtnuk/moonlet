"""What a user is told about mistakes: the message, the place in the file with a mark under it, and help."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass, field

from . import _native
from ._words import shown

__all__ = ["ModelError", "Place", "PlanWarning", "Problem"]


@dataclass(frozen=True)
class Place:
    """A part of a Python file, a topology or a placement."""

    file: str
    line: int
    """From 1, or 0 if it is not in a file: then `text` is an argument of `Topology` or an entry of the dictionary of a `Placement`."""
    column: int
    """From 1, in characters. 0 if only the line is known; then `text` is empty."""
    end: int
    """The column after the last one, in the same line."""
    text: str
    """The line."""
    entry: bool = False
    """If the dictionary of a `Placement` is not in the call at `line`: `text` is an entry of it, and `column` and `end` count in it."""

    @staticmethod
    def _of(file: str, lines: list[str], node: ast.AST) -> Place:
        first, start = getattr(node, "lineno", 1), getattr(node, "col_offset", 0)
        last, stop = getattr(node, "end_lineno", None) or first, getattr(node, "end_col_offset", None) or start + 1
        text = lines[first - 1].rstrip("\r\n") if first <= len(lines) else ""
        # ast counts bytes
        column = len(text.encode()[:start].decode(errors="ignore"))
        end = len(text.encode()[:stop].decode(errors="ignore")) if last == first else len(text)
        return Place(file, first, column + 1, max(end, column + 1) + 1, text)

    def __str__(self) -> str:
        return f"{self.where()}:{self.column}" if self.line and self.column and not self.entry else self.where()

    def where(self) -> str:
        """`model.py:12`"""
        return f"{shown(self.file)}:{self.line}" if self.line else self.file

    def mark(self) -> str:
        if not self.column:
            return ""
        text = self.text.replace("\t", " ")
        indent = len(text) - len(text.lstrip())
        return f"  | {text[indent:]}\n  | {' ' * (self.column - 1 - indent)}{'^' * max(1, self.end - self.column)}\n"


@dataclass(frozen=True)
class Problem:
    """One mistake, or one thing that is probably a mistake."""

    message: str
    place: Place | None = None
    help: tuple[str, ...] = ()
    calls: tuple[tuple[str, Place | None], ...] = field(default=(), compare=False)
    """The calls that led here, innermost first."""
    divided: tuple[Place, ...] = field(default=(), compare=False)
    """If the model cannot be compiled: the lines of the placement that divide what is computed at `place`."""
    warning: bool = False
    """A warning does not stop anything."""
    ranks: tuple[int, ...] = ()
    """The ranks of a PyTorch program that do this, if it is about one."""
    shapes: tuple[_native.Row, ...] = ()
    """The shapes that the message compares, with their wrong axes. They are written under the place."""
    notes: tuple[str, ...] = ()
    """Why it is so, and what comes from it."""

    def __str__(self) -> str:
        who = [f"rank {' '.join(map(str, self.ranks))}"] if self.ranks else []
        at = ", ".join([*who, *([str(self.place)] if self.place else [])])
        s = f"{at}: " if at else ""
        s += f"{'warning: ' if self.warning else ''}{self.message}\n"
        s += self.place.mark() if self.place else ""
        s += _native.draw(self.shapes)
        s += "".join(f"  note: {n}\n" for n in self.notes)
        s += "".join(f"  help: {h}\n" for h in self.help)
        for name, at in self.calls:
            s += f"  in {name}" + (f", called in {at.where()}: {at.text.strip()}" if at else "") + "\n"
        s += "".join(f"  divided in {at.where()}: {at.text.strip()}\n" for at in self.divided)
        return s.rstrip("\n")


class PlanWarning(UserWarning):
    """`Placement.compile` made a plan that is right, but probably not what was meant, such as devices that all do the same work.

    `warnings.filterwarnings("ignore", category=PlanWarning)` hides them. They stay in `plan.warnings`."""


class ModelError(Exception):
    """The model, what it is compiled with, or a plan cannot be read or has mistakes. All that were found are in `problems`."""

    def __init__(self, problems: Iterable[Problem]) -> None:
        self.problems = tuple(problems)
        super().__init__("\n" + "\n".join(map(str, self.problems)))

    def __reduce__(self) -> tuple[object, ...]:
        # an exception is made again from its text otherwise
        return type(self), (self.problems,), self.__dict__
