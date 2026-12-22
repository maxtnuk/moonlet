"""A finished model: its text, and checking it."""

import os
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .. import _native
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
