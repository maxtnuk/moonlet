"""A finished model: its text, and checking it."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

from .. import _native
from .._at_call import at_the_call
from .._save import save
from .._words import help_text
from ..errors import ModelError, Place, Problem
from .components import Document
from .page import Page
from .render import render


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

    @at_the_call
    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Writes the text to a file, for the command `moonlet`. A file with something else stays as it is, and this raises
        `FileExistsError`. `overwrite=True` replaces it."""
        save(self.text, path, overwrite, "model")

    @at_the_call
    def check(self) -> tuple[Problem, ...]:
        """Checks the text, and gives its warnings. Mistakes raise `ModelError`."""
        return self._flatten()[1]

    @at_the_call
    def flat(self) -> str:
        """The program with one computation in each line."""
        return self._flatten()[0]

    def _flatten(self) -> tuple[str, tuple[Problem, ...]]:
        flat, found = _native.flatten(self.text)
        problems = tuple(map(self.problem, found))
        if flat is None:
            raise ModelError(problems)
        return flat, problems

    def _place(self, at: _native.Place | None) -> Place | None:
        return self._page.place(*at) if at else None

    def _calls(self, all: list[tuple[str, _native.Place | None]]) -> tuple[tuple[str, Place | None], ...]:
        return tuple((name, self._place(at)) for name, at in all)

    def note(self, g: _native.Gathered, written: Callable[[str, str], str]) -> Problem:
        """`written` is how the user writes a line of the placement."""
        help = tuple(help_text(h, written) for h in g.help)
        return Problem(f"note: {g.message}", self._place(g.place), help, self._calls(g.calls))

    def problem(self, p: _native.Problem) -> Problem:
        """The problem with places in the Python code, and help in the words of Python."""

        def words(help: str) -> str:
            help = re.sub(r"([^\s`]+)\[(\w+)=([^[]+) <- ([^[]+)\]", r"put(\1, \3, \4, over=\2)", help)
            help = re.sub(r"\*\[(.*?)\]", r"dot(…, …, over=\1)", help)
            help = re.sub(r"(\w+) : (\{.*?\}) (\w+)", r"\1: \2 @ \3", help)
            help = re.sub(r"rename\((\w+), (\w+) -> (<new axis>)\)", r"rename(\1, \2, to=\3)", help)
            return re.sub(r"write a number in the `dim` line of `(\w+)`", r"give `build` a number for `\1`", help)

        help = tuple(help_text(h, words=words) for h in p.help)
        return Problem(p.message, self._place(p.place), help, self._calls(p.calls), warning=p.warning, shapes=tuple(p.shapes))
