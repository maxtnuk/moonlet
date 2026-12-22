"""A compiled model, and the texts besides the model that it is made from."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from .. import _native
from ..errors import Place, Problem, shown


@dataclass(frozen=True)
class System:
    """A program for all devices: a system IR file."""

    text: str = field(repr=False)
    warnings: tuple[Problem, ...] = ()
    """What is probably a mistake in the model or the placement."""

    def save(self, path: str | os.PathLike[str]) -> None:
        # the same bytes on every system
        Path(path).write_text(self.text, encoding="utf-8", newline="\n")


@dataclass(frozen=True)
class Given:
    """The text of a topology or a placement."""

    file: str | None
    """`None` if the user did not write it, so that no place in it can be shown."""
    text: str

    @staticmethod
    def of(what: str | os.PathLike[str], name: str) -> Given:
        if not isinstance(what, str):
            # line ends stay as they are, as in the command
            return Given(os.fspath(what), Path(what).read_text(encoding="utf-8", newline=""))
        if "\n" not in what and what.endswith(".moonlet"):
            raise TypeError(f"the {name} is the name of a file, but a str has to be the text itself. For the file, write Path({what!r})")
        return Given(f"<{name}>", what)

    def place(self, at: _native.Place | None) -> Place | None:
        if not self.file or not at:
            return None
        line, column, length = at
        return Place(self.file, line, column, column + length, self.text.split("\n")[line - 1].rstrip("\r"))

    def problem(self, p: _native.Problem) -> Problem:
        message, place = p.message, self.place(p.place)
        if self.file and not place:
            # not about a single line; the command says the file too
            message = f"{shown(self.file)}: {message}"
        return Problem(message, place, tuple(p.help), warning=p.warning)
