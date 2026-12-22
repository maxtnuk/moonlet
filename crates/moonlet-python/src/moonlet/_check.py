"""The text of a model, and checking it."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import _native
from ._problem import ModelError, Place, Problem
from ._text import Page


@dataclass(frozen=True)
class Model:
    """A finished logical program."""

    name: str
    """The name of its first function."""
    text: str
    _page: Page = field(repr=False, compare=False)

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

    def _flatten(self) -> tuple[str, tuple[Problem, ...]]:
        flat, found = _native.flatten(self.text)
        problems = tuple(map(self._problem, found))
        if flat is None:
            raise ModelError(problems)
        return flat, problems

    def _problem(self, p: _native.Problem) -> Problem:
        """With places in the Python code, and help in its words."""

        def place(at: _native.Place | None) -> Place | None:
            return self._page.place(*at) if at else None

        help = tuple(re.sub(r"\*\[(.*?)\]", r"dot(…, …, over=\1)", h) for h in p.help)
        return Problem(p.message, place(p.place), help, tuple((name, place(at)) for name, at in p.calls), p.warning)
