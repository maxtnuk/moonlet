"""A finished model: its text, and checking it."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from .. import _native
from .._at_call import at_the_call
from .._save import save
from .._text import Document, Page, UpTo
from .._text.render import render
from .._words import help_text, needs_new_python
from ..errors import ModelError, Place, Problem


@dataclass(frozen=True, init=False, eq=False)
class Model:
    """What is computed, without devices: a function, with a size for each of its axes.

        Model(mlp, {"tok": 8, "hidden": 4}, eps=1e-5)

    The function and those that it calls are read, and never run. A size is a number, or `UpTo(4096)` for one that differs from run to
    run. What the function needs besides tensors and weights is given by name, as `eps` here. The text of a model does not change when
    these settings or the files change later. Mistakes raise `ModelError`."""

    name: str
    """The name of its first function."""
    _document: Document = field(repr=False)

    @at_the_call
    def __init__(self, function: Callable[..., Any], sizes: Mapping[str, int | UpTo], /, **settings: Any) -> None:
        if sys.version_info < (3, 14):
            raise RuntimeError(needs_new_python())
        # its files have newer syntax, and this one is also imported by an older Python
        from .._eval import evaluate  # noqa: PLC0415

        name, document = evaluate(function, sizes, settings)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_document", document)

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

    def _source(self, line: int, column: int | None = None) -> Place | None:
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
        problems = tuple(map(self._problem, found))
        if flat is None:
            raise ModelError(problems)
        return flat, problems

    def _place(self, at: _native.Place | None) -> Place | None:
        return self._page.place(*at) if at else None

    def _calls(self, all: list[tuple[str, _native.Place | None]]) -> tuple[tuple[str, Place | None], ...]:
        return tuple((name, self._place(at)) for name, at in all)

    def _note(self, g: _native.Gathered, written: Callable[[str, str], str]) -> Problem:
        """`written` is how the user writes a line of the placement."""
        help = tuple(help_text(h, written) for h in g.help)
        return Problem(f"note: {g.message}", self._place(g.place), help, self._calls(g.calls))

    def _problem(self, p: _native.Problem) -> Problem:
        """The problem with places in the Python code, and help in the words of Python."""

        def words(help: str) -> str:
            help = re.sub(r"([^\s`]+)\[(\w+)=([^[]+) <- ([^[]+)\]", r"put(\1, \3, \4, over=\2)", help)
            help = re.sub(r"\*\[(.*?)\]", r"dot(…, …, over=\1)", help)
            help = re.sub(r"(\w+) : (\{.*?\}) (\w+)", r"\1: \2 @ \3", help)
            help = re.sub(r"rename\((\w+), (\w+) -> (<new axis>)\)", r"rename(\1, \2, to=\3)", help)
            return re.sub(r"write a number in the `dim` line of `(\w+)`", r"give `Model` a number for `\1`", help)

        help = tuple(help_text(h, words=words) for h in p.help)
        return Problem(p.message, self._place(p.place), help, self._calls(p.calls), warning=p.warning, shapes=tuple(p.shapes))
