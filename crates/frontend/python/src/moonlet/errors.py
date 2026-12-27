"""What a user is told about mistakes: the message, the place in the file with a mark under it, and help."""

from __future__ import annotations

import ast
import difflib
import os
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import wraps
from math import prod

from . import _native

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
    def of(file: str, lines: list[str], node: ast.AST) -> Place:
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


def in_file(before: str, after: str) -> str:
    """A line of a placement: `("k →", "whole")` → `k → whole`, `("node,chip", "ffn")` → `node,chip: ffn`"""
    return f"{before}{'' if before.endswith('→') else ':'} {after}"


def help_text(help: Iterable[str | tuple[str, str]], line: Callable[[str, str], str] = in_file, words: Callable[[str], str] = str) -> str:
    """The parts of a help. The pairs in it are lines of a placement."""
    return "".join(words(part) if isinstance(part, str) else code(line(*part)) for part in help)


def shown(file: str) -> str:
    """The path from the current folder, for a file in it: `/work/models/mlp.py` → `models/mlp.py` in `/work`."""
    try:
        short = os.path.relpath(file)
    except ValueError:
        return file
    return file if short.startswith("..") else short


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

    def __str__(self) -> str:
        who = [f"rank {' '.join(map(str, self.ranks))}"] if self.ranks else []
        at = ", ".join([*who, *([str(self.place)] if self.place else [])])
        s = f"{at}: " if at else ""
        s += f"{'warning: ' if self.warning else ''}{self.message}\n"
        s += self.place.mark() if self.place else ""
        s += _native.draw(self.shapes)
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


def at_the_call[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """For what users call: the traceback of a `ModelError` ends at their line, and that of the `FileExistsError` of `save`. Of any other
    exception it stays whole, since that can be a mistake of this package."""

    @wraps(function)
    def call(*args: P.args, **more: P.kwargs) -> R:
        try:
            return function(*args, **more)
        except (ModelError, FileExistsError) as e:
            e.__traceback__ = None
            # `raise e` would add this line
            raise

    return call


def code(x: object) -> str:
    return f"`{x}`"


def codes(all: Iterable[object], between: str = ", ") -> str:
    """`codes(["a", "b"], " and ")` → `` `a` and `b` ``"""
    return between.join(map(code, all))


def near(word: str, all: Iterable[str]) -> tuple[str, ...]:
    """`near("hiden", ["tok", "hidden"])` → ``("did you mean `hidden`?",)``"""
    found = difflib.get_close_matches(word, sorted(set(all)), 1, 0.7)
    return (f"did you mean `{found[0]}`?",) if found else ()


_PRODUCT = "write `dot(x, w, over=…)` with the axis to sum over, and `dot` from `moonlet.ops`"
_REGROUPED = (
    "write `flatten(x, (a, b), to=c)` to make one axis of several, or `unflatten(x, c, to=(a, b), sizes=(4, ...))` for several of one, "
    "with both from `moonlet.ops`"
)
_JOINED = "write `join((x, y), (a, b), to=c)` with the axis of each, and `join` from `moonlet.ops`"
_ORDER = "leave it out: axes have names here, and their order says nothing"
_ELSEWHERE = {
    **dict.fromkeys(("bmm", "inner", "matmul", "mm", "mv", "tensordot"), _PRODUCT),
    **dict.fromkeys(("reshape", "view"), _REGROUPED),
    **dict.fromkeys(("cat", "concat", "concatenate"), _JOINED),
    **dict.fromkeys(("T", "mT", "movedim", "permute", "swapaxes", "transpose"), _ORDER),
    "mean": "write `sum(x, over=…) / n`, with `sum` from `moonlet.ops`, and with the size of the axis as a setting `n: int`",
}
"""What the operations of a model are instead of functions of PyTorch and NumPy."""


def elsewhere(name: str) -> tuple[str, ...]:
    return (_ELSEWHERE[name],) if name in _ELSEWHERE else ()


def regrouped(x: str, axes: Sequence[tuple[str, int]], shape: Sequence[int]) -> tuple[str, ...]:
    """Help for `x.reshape(shape)` with the names of the axes, if just one group of axes becomes one axis, or one axis becomes several.

    `regrouped("y", [("tok", 5), ("head", 2), ("hd", 4)], [5, 8])` is about `head` and `hd`. Otherwise it is empty: what was meant is not known then.
    """
    sizes, into = [n for _, n in axes], list(shape)
    if into.count(-1) == 1 and (rest := -prod(into)):
        into[into.index(-1)] = prod(sizes) // rest
    # an axis of 1 can belong to either side of it
    if prod(sizes) != prod(into) or min((*sizes, *into), default=0) < 2:
        return ()
    groups: list[tuple[list[str], list[int]]] = []
    i = j = 0
    while i < len(sizes):
        a, b = i + 1, j + 1
        while (m := prod(sizes[i:a])) != (n := prod(into[j:b])):
            a, b = (a + 1, b) if m < n else (a, b + 1)
        if (a - i, b - j) != (1, 1):
            groups.append(([name for name, _ in axes[i:a]], into[j:b]))
        i, j = a, b
    match groups:
        case [(names, [_])]:
            all = f"({', '.join(names)})"
            return (
                f"leave it out if the next step sums over {codes(names, ' and ')}: `dot({x}, …, over={all})` does that at once",
                f"or write `flatten({x}, {all}, to=…)` to make one axis of them, with `flatten` from `moonlet.ops`",
            )
        case [([name], parts)]:
            return (
                f"write `unflatten({x}, {name}, to=({', '.join('…' for _ in parts)}), sizes=({', '.join(map(str, parts))}))`, with `unflatten` from `moonlet.ops`",
            )
    return ()


def has_formula(name: str) -> bool:
    """Whether `own_operation` says what to write."""
    return name in _ELSEWHERE or any(name == f for f, *_ in _native.formulas())


def operation(name: str, values: Sequence[str] = ("x",), axes: Sequence[str] = (), numbers: Sequence[str] = ()) -> str:
    """How to define an operation that a device program computes. That each axis is whole is never wrong."""
    shape = f"{{{', '.join(('*rest', *axes))}}}"
    quoted = ", ".join(f'"{a}"' for a in axes)
    rules = f"(whole={quoted if len(axes) == 1 else f'({quoted})'})" if axes else ""
    inputs = [*(f"{v}: {shape}" for v in values), *(("*", *numbers) if numbers else ())]
    return f"`@op{rules}` above `def {name}[{shape[1:-1]}]({', '.join(inputs)}) -> {shape}: ...`"


def own_operation(name: str, over: bool = False) -> tuple[str, ...]:
    """Help for somebody who calls an operation that moonlet does not have. `over`: the call names an axis."""
    if name in _ELSEWHERE:
        return elsewhere(name)
    head = f"def {name}(x: {{...}}) -> {{...}}: return"
    if found := next((f for f in _native.formulas() if f[0] == name), None):
        _, formula, only = found
        used = ", ".join(sorted({*re.findall(r"(\w+)\(", formula)}))
        needs = f"`from moonlet.ops import {used}`, and " if used else ""
        return (f"write it as a function: {needs}`{head} {formula}`", *([only] if only else []))
    return (
        f"write it as a function, with a formula of the operations that there are: `{head} …`",
        f"only if a device program of yours computes it: `from moonlet.ops import op`, and {operation(name, axes=['over'] if over else [])}",
    )


def no_operation(name: str, all: Iterable[str], over: bool = False) -> tuple[str, ...]:
    """Help for a name that is not among `all`. For `gelu`, a name like it would be another computation."""
    like = () if name in _ELSEWHERE or _native.is_another(name) else near(name, all)
    return (*like, *own_operation(name, over))


def no_instruction(name: str) -> tuple[str, ...]:
    """Help for somebody whose plan has an instruction that does not exist."""
    if name in ("dot", "mm", "bmm", "einsum", "tensordot"):
        return (f"a plan calls it `matmul`, with `contract=` for the axes to sum over: write `matmul` in place of `{name}`",)
    if not _native.is_another(name) and (like := near(name, (n for n, *_ in _native.operations() if not _native.op_line(n)))):
        return like
    return ("change the model in place of the plan, and compile it again", *own_operation(name))


def needs_new_python() -> str:
    return (
        f"models need Python 3.14 or newer, and this is {'.'.join(map(str, sys.version_info[:3]))}. "
        "Before 3.14 there are `moonlet.torch`, `Plan.of` and `Plan.follow` of `moonlet.model`, and `moonlet.view.show`"
    )
