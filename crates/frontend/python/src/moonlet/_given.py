"""The text of a topology or a placement, and where a part of it was written: in a file, or in the arguments of a call."""

from __future__ import annotations

import ast
import linecache
import os
import re
import sys
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path

from . import _native
from .errors import Place, Problem, in_file, shown


@dataclass(frozen=True)
class Entry:
    """What one line of the text was made from: `.group("node", 2, "ib")` for `level node = chip × 2  ib`."""

    text: str
    same: tuple[tuple[int, int, int], ...] = ()
    """The parts that stand in the line too: the first column there, the length, and the first column here."""
    key: str = ""
    value: str = ""
    """If the text is an entry of a dictionary."""

    def place(self, name: str, column: int, length: int) -> Place:
        for start, size, here in self.same:
            if start <= column <= start + size:
                here += column - start
                return Place(name, 0, here, here + max(1, length), self.text)
        return self.all(name)

    def all(self, name: str) -> Place:
        return Place(name, 0, 1, len(self.text) + 1, self.text)


def one_line(text: str) -> str:
    """`text` as it is, or an error if it is more than a part of a line."""
    if "#" in text or len(text.splitlines()) > 1 or text.endswith(("\n", "\r")):
        raise ValueError(f"{text!r} has to be one line without a comment")
    return text


def spaced(key: str) -> str:
    """The key of a dictionary with the same spaces in every case: `node, chip` → `node,chip`, `x→chip` → `x -> chip`"""
    return re.sub(r"\s*(->|→)\s*", " -> ", re.sub(r"\s*([,.])\s*", r"\1", key)).strip()


@dataclass(frozen=True)
class Caller:
    """The call of this package in the user's code. Its file is only read if there is something to say about it."""

    file: str
    at: tuple[int, int | None, int | None, int | None]
    """The first and the last line, and the first column and the one after the last, in bytes."""

    @staticmethod
    def here() -> Caller | None:
        frame = sys._getframe(1)
        while frame and frame.f_globals.get("__name__", "").partition(".")[0] == __package__:
            frame = frame.f_back
        if not frame:
            return None
        first, last, start, stop = next(islice(frame.f_code.co_positions(), frame.f_lasti // 2, None), (None,) * 4)
        return Caller(frame.f_code.co_filename, (first or frame.f_lineno, last, start, stop))

    def place(self, entry: Entry, place: Place) -> Place:
        """Where the part `place` of an entry is in the file. If the dictionary is not written in the call itself, only the line of the call is
        known."""
        lines, found = self.find(entry)
        if not lines:
            return place
        if not found:
            return replace(place, file=self.file, line=self.at[0], entry=True)
        in_value = place.column > len(entry.key) + 2
        node, written, start = (found[1], entry.value, len(entry.key) + 6) if in_value else (found[0], entry.key, 2)
        whole = Place.of(self.file, lines, node)
        # an r before the string, a backslash in it or other spaces move the columns
        exact = whole.text[whole.column : whole.end - 2] == written
        if place.end - place.column >= len(place.text) or not exact:
            return whole
        first = whole.column + 1 - start
        return replace(whole, column=first + place.column, end=first + place.end)

    def line(self, entry: Entry, place: Place) -> Place:
        """The place with the number of the line in which the entry stands. Of the text of that line, only the entry is shown."""
        lines, found = self.find(entry)
        return replace(place, file=self.file, line=found[0].lineno if found else self.at[0], entry=True) if lines else place

    def find(self, entry: Entry) -> tuple[list[str], tuple[ast.Constant, ast.Constant] | None]:
        """The lines of the file, and the key and the value of the entry if they are there once."""
        lines = linecache.getlines(self.file)
        try:
            tree = ast.parse("".join(lines))
        except (SyntaxError, ValueError):
            return [], None
        for n in ast.walk(tree):
            if isinstance(n, ast.expr) and (n.lineno, n.end_lineno, n.col_offset, n.end_col_offset) == self.at:
                found = [x for d in ast.walk(n) if isinstance(d, ast.Dict) for x in same(d, entry)]
                return lines, found[0] if len(found) == 1 else None
        return lines, None


def same(d: ast.Dict, entry: Entry) -> list[tuple[ast.Constant, ast.Constant]]:
    """What is written in `d` for this entry. A key can have several values, in a list."""
    return [
        (key, v)
        for key, value in zip(d.keys, d.values, strict=True)
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and spaced(key.value) == entry.key
        for v in (value.elts if isinstance(value, ast.List | ast.Tuple) else [value])
        if isinstance(v, ast.Constant) and v.value == entry.value
    ]


@dataclass(frozen=True)
class Given:
    text: str
    name: str = field(compare=False)
    """The name of the file, or for example `<placement>`."""
    entries: tuple[Entry | None, ...] | None = field(default=None, compare=False)
    """What each line was made from, if the user did not write the text."""
    caller: Caller | None = field(default=None, repr=False, compare=False)
    """Where the call with the entries is: file and line."""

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
            if not entry:
                return None
            place = entry.place(self.name, column, length)
            return self.caller.place(entry, place) if self.caller else place
        return Place(self.name, line, column, column + length, self.text.split("\n")[line - 1].rstrip("\r"))

    def divides(self, at: _native.Place | None) -> Place | None:
        """The line of a placement that divides something, for a mistake that is somewhere else."""
        entry = self.entries[at[0] - 1] if at and self.entries is not None else None
        return self.caller.line(entry, entry.all(self.name)) if entry and self.caller else self.place(at)

    def line(self, before: str, after: str, *more: str) -> str:
        """A line of a placement, in the way that the user writes them. `more`: the values of other lines with the same key."""
        if self.entries is None:
            return " and ".join(in_file(before, a) for a in (after, *more))
        key = before.replace("→", "->")
        # `→ whole` leaves out the values, and a key cannot begin with an arrow
        value = f'"{after}"' if not more else "[" + ", ".join(f'"{a}"' for a in (after, *more)) + "]"
        return f'"{"… " if key.startswith("->") else ""}{key}": {value}'

    def help(self, parts: list[str | tuple[str, str]]) -> str:
        """`chip: head and chip: ffn` → `"chip": ["head", "ffn"]`, because Python drops the first of two entries with the same key."""
        out: list[str | tuple[str, ...]] = []
        for part in parts:
            if isinstance(part, tuple) and len(out) > 1 and out[-1] == " and " and isinstance(out[-2], tuple) and out[-2][0] == part[0]:
                out[-2:] = [(*out[-2], part[1])]
            else:
                out.append(part)
        return "".join(p if isinstance(p, str) else self.line(*p) for p in out)

    def problem(self, p: _native.Problem) -> Problem:
        message, place = p.message, self.place(p.place)
        if not place:
            # not about a single line; the command says the file too
            message = f"{shown(self.name)}: {message}"
        return Problem(message, place, tuple(map(self.help, p.help)), warning=p.warning)
