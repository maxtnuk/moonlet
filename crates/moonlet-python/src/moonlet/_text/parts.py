"""Text in the making: it knows which Python code wrote each part, and axes get their names at the end."""

import ast
from dataclasses import dataclass

from .._source import File


@dataclass(eq=False)
class Axis:
    """An axis of the whole model. Two are the same only if they are the same object."""

    name: str
    size: int | None = None


@dataclass(frozen=True)
class Mark:
    """Text that was written because of a part of a Python file."""

    file: File
    node: ast.AST
    parts: Text


@dataclass(eq=False)
class Function:
    """A function of the text. It uses the names of the axes of its first call."""

    name: str
    inputs: list[Text]
    tail: Text
    """What stands after the inputs: the shape of the result."""
    lines: list[Text]
    axes: list[Axis]
    used: set[str]
    """The names of axes in it, also in the functions it calls."""


@dataclass(frozen=True)
class Call:
    """The name of a function that is called. `axes` are its axes, as they are called here."""

    function: Function
    axes: tuple[Axis, ...]


@dataclass(frozen=True)
class Renamed:
    """The `ffn=wide` at the end of a call."""

    call: Call


type Text = tuple[str | Axis | Mark | Call | Renamed, ...]


def join(all: list[Text], by: str) -> Text:
    out: list = []
    for i, t in enumerate(all):
        out += [by, *t] if i else t
    return tuple(out)


def key(texts: list[Text]) -> tuple[tuple, list[Axis]]:
    """The text without the names of its axes, and the axes in the order in which they occur."""
    axes: dict[Axis, int] = {}
    out: list = []

    def walk(text: Text) -> None:
        for t in text:
            match t:
                case str():
                    out.append(t)
                case Axis():
                    out.append(axes.setdefault(t, len(axes)))
                case Mark():
                    walk(t.parts)
                case Call():
                    out.append((id(t.function), *(axes.setdefault(a, len(axes)) for a in t.axes)))
                case Renamed():
                    pass

    for t in texts:
        walk(t)
        out.append("\n")
    # "a" "b" and "ab" are the same text
    joined: list = []
    for o in out:
        if isinstance(o, str) and joined and isinstance(joined[-1], str):
            joined[-1] += o
        else:
            joined.append(o)
    return tuple(joined), list(axes)


def renamed(c: Call) -> dict[str, str]:
    f = c.function
    names = {a.name: b.name for a, b in zip(f.axes, c.axes, strict=True) if a.name != b.name}
    # another function below uses this name for something that is renamed there. Saying it again keeps them apart
    names |= {b: b for b in list(names.values()) if b in f.used and b not in names}
    return names


def seen_in(text: Text) -> set[Axis]:
    out: set[Axis] = set()
    for t in text:
        match t:
            case Axis():
                out.add(t)
            case Mark():
                out |= seen_in(t.parts)
            case Call():
                out |= {*t.axes}
    return out


def below(text: Text) -> set[str]:
    """The names of axes in the functions that are called."""
    out: set[str] = set()
    for t in text:
        match t:
            case Mark():
                out |= below(t.parts)
            case Call():
                out |= t.function.used
    return out
