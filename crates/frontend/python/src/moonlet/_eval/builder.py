"""What a build knows, and the parts that do it."""

import ast
from collections.abc import Mapping, Sequence
from typing import Any

from .. import _native
from .._at_call import at_the_call
from .._source import File, Reader, Reported
from .._text import Model, UpTo
from ..errors import ModelError, Place, Problem
from .binding import Binding
from .calls import Calls
from .definitions import Definitions
from .expressions import Expressions
from .functions import Functions
from .groups import Groups
from .heads import Heads
from .lines import Lines
from .loops import Loops
from .names import Names
from .operations import Operations
from .program import Program
from .values import Frame

MAX_WORK = 1_000_000
OPERATIONS = frozenset(name for name, *_ in _native.operations()) | {"outer", "position", "window"}
"""What is called by name in the text. No function can have such a name there."""


class Builder:
    """For one build only."""

    def __init__(self) -> None:
        self.problems: list[Problem] = []
        self.stack: tuple[tuple[str, Place | None], ...] = ()
        """The calls that led to what is evaluated now, innermost first."""
        self.name = ""
        """The name of the first function of the text."""
        self.taken: set[str] = set()
        self.op_lines: dict[str, str] = {}
        """The `op` lines that the text needs, by name, because not every program can call what the model does."""
        self.work = 0
        self.reader = Reader(self.report)

        self.names = Names(self)
        self.expressions = Expressions(self)
        self.operations = Operations(self)
        self.definitions = Definitions(self)
        self.heads = Heads(self)
        self.calls = Calls(self)
        self.binding = Binding(self)
        self.functions = Functions(self)
        self.lines = Lines(self)
        self.loops = Loops(self)
        self.groups = Groups(self)
        self.program = Program(self)

    def report(self, file: File, node: ast.AST, message: str, *help: str, shapes: Sequence[_native.Row] = ()) -> None:
        p = Problem(message, file.place(node), help, self.stack, shapes=tuple(shapes))
        self.reader.count += 1
        if p not in self.problems:
            self.problems.append(p)

    def unique(self, name: str) -> str:
        """A name that no other function and class of the text has."""
        # an operation is still called by its own name
        base = name + "_" if name in OPERATIONS else name
        name, n = base, 2
        while name in self.taken:
            name, n = f"{base}_{n}", n + 1
        self.taken.add(name)
        return name

    def need(self, f: Frame, node: ast.AST, name: str, line: str) -> None:
        if (before := self.op_lines.get(name)) == line:
            return
        if before:
            self.report(f.d.file, node, f"the model has two operations `{name}`: `{before}` and `{line}`", "give one of them another name")
            raise Reported
        if name in self.taken:
            self.report(f.d.file, node, f"`{name}` is also a function or a class of the model", "give one of them another name")
            raise Reported
        self.op_lines[name] = line
        self.taken.add(name)

    def spend(self, f: Frame, node: ast.AST) -> None:
        self.work += 1
        if self.work > MAX_WORK:
            self.report(f.d.file, node, "this model is too large", "look for loops in loops, and for calls that multiply")
            raise ModelError(self.problems)


@at_the_call
def build(model: Any, sizes: Mapping[str, int | UpTo], /, **settings: Any) -> Model:
    """Reads `model` and the functions it calls, and writes them as a logical program.

        build(mlp, {"tok": 8, "hidden": 4}, eps=1e-5)

    `sizes` has the size of each axis of `model`, or `UpTo(4096)` for one that differs from run to run, and `settings` its inputs that are
    not tensors or weights. The result is text. It does not change when the settings or the files change later.
    """
    try:
        return Builder().program.model(model, sizes, settings)
    except RecursionError:
        raise ModelError(
            [Problem("a formula or a chain of calls is nested too deeply", help=("give parts of it names on lines of their own",))]
        ) from None
