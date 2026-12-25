"""The text of a topology or a placement, and where a part of it was written: in a file, or in the arguments of a call."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import _native
from .errors import Place, Problem, help_text, in_file, shown


@dataclass(frozen=True)
class Entry:
    """What one line of the text was made from: `.group("node", 2, "ib")` for `level node = chip × 2  ib`."""

    text: str
    same: tuple[tuple[int, int, int], ...] = ()
    """The parts that stand in the line too: the first column there, the length, and the first column here."""

    def place(self, name: str, column: int, length: int) -> Place:
        for start, size, here in self.same:
            if start <= column <= start + size:
                here += column - start
                return Place(name, 0, here, here + max(1, length), self.text)
        return self.all(name)

    def all(self, name: str) -> Place:
        return Place(name, 0, 1, len(self.text) + 1, self.text)


def one_line(text: str) -> str:
    """An error if it is more than a part of a line."""
    if "#" in text or len(text.splitlines()) > 1 or text.endswith(("\n", "\r")):
        raise ValueError(f"{text!r} has to be one line without a comment")
    return text


@dataclass(frozen=True)
class Given:
    text: str
    name: str = field(compare=False)
    """Of the file, or for example `<placement>`."""
    entries: tuple[Entry | None, ...] | None = field(default=None, compare=False)
    """What each line was made from, if the user did not write the text."""

    @staticmethod
    def of(what: str | os.PathLike[str], name: str) -> Given:
        """A `Path` is a file, a `str` is the text itself."""
        if not isinstance(what, str):
            # line ends stay as they are, as in the command
            with open(what, encoding="utf-8", newline="") as f:
                return Given(f.read(), os.fspath(what))
        if "\n" not in what and what.endswith(".moonlet"):
            raise TypeError(f"the {name} is the name of a file, but a str has to be the text itself. For the file, write Path({what!r})")
        return Given(what, f"<{name}>")

    def save(self, path: str | os.PathLike[str]) -> None:
        # the same bytes on every system
        Path(path).write_text(self.text, encoding="utf-8", newline="")

    def place(self, at: _native.Place | None) -> Place | None:
        if not at:
            return None
        line, column, length = at
        if self.entries is not None:
            entry = self.entries[line - 1]
            return entry.place(self.name, column, length) if entry else None
        return Place(self.name, line, column, column + length, self.text.split("\n")[line - 1].rstrip("\r"))

    def line(self, before: str, after: str) -> str:
        """A line of a placement, in the way that the user writes them."""
        if self.entries is None:
            return in_file(before, after)
        key = before.replace("→", "->")
        # `→ whole` leaves out the values, and a key cannot begin with an arrow
        return f'"{"… " if key.startswith("->") else ""}{key}": "{after}"'

    def problem(self, p: _native.Problem) -> Problem:
        message, place = p.message, self.place(p.place)
        if not place:
            # not about a single line; the command says the file too
            message = f"{shown(self.name)}: {message}"
        return Problem(message, place, tuple(help_text(h, self.line) for h in p.help), warning=p.warning)
