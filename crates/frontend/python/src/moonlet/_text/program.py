"""A finished model: its text, checking it, and compiling it."""

import os
import re
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from .. import _native
from ..errors import ModelError, Place, Problem
from .components import Document
from .page import Page
from .render import render
from .system import Gathered, Given, System


@dataclass(frozen=True, eq=False)
class Model:
    """A finished logical program. Its text is written when it is first needed."""

    name: str
    """The name of its first function."""
    _document: Document = field(repr=False)

    @cached_property
    def _page(self) -> Page:
        return render(self._document)

    @property
    def text(self) -> str:
        return self._page.text

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Model) and (self.name, self.text) == (other.name, other.text)

    def __hash__(self) -> int:
        return hash((self.name, self.text))

    def __getstate__(self) -> dict[str, object]:
        # a copy for another process has the text. The source files behind it cannot go there
        return {"name": self.name, "_page": self._page}

    def source(self, line: int, column: int | None = None) -> Place | None:
        """The Python code that wrote a line of the text, or a place in it. Both numbers are from 1."""
        return self._page.place(line, column)

    def save(self, path: str | os.PathLike[str]) -> None:
        Path(path).write_text(self.text, encoding="utf-8")

    def check(self) -> tuple[Problem, ...]:
        """Checks the text, and gives its warnings. Mistakes raise `ModelError`."""
        return self._flatten()[1]

    def flat(self) -> str:
        """The program with one computation in each line."""
        return self._flatten()[0]

    def compile(self, topology: str | os.PathLike[str], placement: str | os.PathLike[str] | None = None, *, compare: bool = True) -> System:
        """Makes a program for all devices of the topology, divided as the placement says.

        A `Path` is a file, a `str` is the text itself. Without a placement, nothing is divided: every device computes
        everything. The `use` lines of a placement are not followed, because its model and topology are given here.
        Mistakes raise `ModelError`: what cannot be computed like this at the Python code, with the lines of the placement
        that divide it, and mistakes in the topology and the placement at their own lines.

        The result is compared with the model, without running it. If it computes something else, that is a mistake of the
        compiler and raises `RuntimeError`; if that cannot be told, there is a warning. `compare=False` leaves this out."""
        devices = Given.of(topology, "topology")
        placed = Given(None, f"place {self.name} on G:\n") if placement is None else Given.of(placement, "placement")
        text, *found, gathers = _native.compile(self.text, devices.text, placed.text, compare)
        in_model, on_devices, in_placement = found
        at_code = [replace(self._problem(p), divided=tuple(filter(None, map(placed.place, p.divided)))) for p in in_model]
        problems = (*at_code, *map(devices.problem, on_devices), *map(placed.problem, in_placement))
        if text is None:
            raise ModelError(p for p in problems if not p.warning)
        return System(text, problems, tuple(Gathered.of(g, self._note(g)) for g in gathers))

    def _flatten(self) -> tuple[str, tuple[Problem, ...]]:
        flat, found = _native.flatten(self.text)
        problems = tuple(map(self._problem, found))
        if flat is None:
            raise ModelError(problems)
        return flat, problems

    def _place(self, at: _native.Place | None) -> Place | None:
        return self._page.place(*at) if at else None

    def _calls(self, all: list[tuple[str, _native.Place | None]]) -> tuple[tuple[str, Place | None], ...]:
        return tuple((name, self._place(at)) for name, at in all)

    def _note(self, g: _native.Gathered) -> Problem:
        help = (f"to write it in the placement: {g.line}",) if g.line else ()
        return Problem(f"note: {g.message}", self._place(g.place), help, self._calls(g.calls))

    def _problem(self, p: _native.Problem) -> Problem:
        """With places in the Python code, and help in its words."""

        def words(help: str) -> str:
            help = re.sub(r"\*\[(.*?)\]", r"dot(…, …, over=\1)", help)
            help = re.sub(r"(\w+) : (\{.*?\}) (\w+)", r"\1: \2 @ \3", help)
            return re.sub(r"write a number in the dim line of (\w+)", r"give build a number for \1", help)

        help = tuple(map(words, p.help))
        return Problem(p.message, self._place(p.place), help, self._calls(p.calls), warning=p.warning)
