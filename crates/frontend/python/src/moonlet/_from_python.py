"""The text of a topology or a placement, made from what Python has: the calls of `Topology`, and the dictionary of a `Placement`."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal

from . import _native
from ._given import Caller, Entry, Given, one_line, spaced
from ._words import code
from .errors import ModelError, Place, Problem

type Lines = Mapping[str, str | Sequence[str]]
"""The lines of a placement: before the colon, and after it."""


class Call:
    """A call, and the line of the text that it stands for: `.group("node", 2, "ib")` and `level node = chip × 2  ib`."""

    def __init__(self, name: str) -> None:
        self.line, self._python = "", f"{name}("
        self._same: list[tuple[int, int, int]] = []
        self._wrong: tuple[str, tuple[str, ...], tuple[int, int]] | None = None

    @property
    def shown(self) -> str:
        return self._python + ")"

    @property
    def entry(self) -> Entry:
        return self.after("")

    def after(self, front: str) -> Entry:
        """What the line `front` + `line` was made from."""
        return Entry(self.shown, tuple((column + len(front), size, here) for column, size, here in self._same))

    def only(self, text: str, *, key: str = "") -> Call:
        """An argument that the line does not have in this form."""
        self._python += self._comma(key) + text
        return self

    def then(self, text: str) -> Call:
        self.line += text
        return self

    def word(self, before: str, value: str, *, key: str = "") -> Call:
        """The next argument, which comes after `before` in the line."""
        self._add(before, one_line(string(value)), key, '"')
        if not value or re.search(r"\s", value):
            self.refuse(f"`{value}` is not one word")
        return self

    def number(self, before: str, text: str, *, key: str = "") -> Call:
        self._add(before, text, key, "")
        return self

    def bandwidth(self, bw: float | None) -> Call:
        if isinstance(bw, str):
            raise TypeError(f"`bw` has to be a number, not `{bw!r}`")
        return self if bw is None else self.number(" bw=", plain(bw), key="bw")

    def _add(self, before: str, text: str, key: str, quote: str) -> None:
        self.line += before
        self._python += self._comma(key) + quote
        self._same.append((len(self.line) + 1, len(text), len(self._python) + 1))
        self.line += text
        self._python += text + quote

    def _comma(self, key: str) -> str:
        return ("" if self._python.endswith("(") else ", ") + (f"{key}=" if key else "")

    def refuse(self, message: str, *help: str, whole: bool = False) -> None:
        """Notes a mistake in the last argument, or in the whole call. The first one counts."""
        _, size, here = self._same[-1]
        self._wrong = self._wrong or (message, help, (0, 0) if whole else (here, size))

    def check(self, name: str) -> None:
        if self._wrong:
            message, help, (here, size) = self._wrong
            place = Place(name, 0, here, here + max(1, size), self.shown) if here else self.entry.all(name)
            raise ModelError([Problem(message, place, help)])


def read(given: Given, call: Call | None = None, help: tuple[str, ...] = ()) -> tuple[tuple[str, ...], bool]:
    """The device and the levels, and whether anything else joins devices. `call` made the last line. The lines before it are right."""
    levels, joined, wrong = _native.topology(given.text)
    if not wrong:
        return tuple(levels), joined
    problem = given.problem(wrong)
    if call and not wrong.place:
        # the lines do not fit together. The line itself is shown as the call
        lines = given.text.splitlines()
        message = next((m for line in lines if (m := wrong.message.removesuffix(f": `{line}`")) != wrong.message), wrong.message)
        advice = problem.help
        for line, entry in zip(lines, given.entries or (), strict=False):
            if entry:
                advice = tuple(h.replace(f"`{line}  ring`", code(f'{entry.text.removesuffix(")")}, shape="ring")')) for h in advice)
        problem = Problem(message, call.entry.all(given.name), advice)
    raise ModelError([replace(problem, help=(*problem.help, *help))])


def string(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"`{value!r}` has to be a `str`")
    return value


def plain(n: float) -> str:
    """`900.0` → `900`, `1e-7` → `0.0000001`: a topology has no exponents."""
    text = f"{Decimal(str(n)):f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def rows(lines: Lines) -> dict[str, tuple[str, ...]]:
    """The lines of every key, which is always spaced in the same way so that `|` finds it."""
    all: dict[str, tuple[str, ...]] = {}
    for written, value in lines.items():
        key = spaced(written)
        if key in all:
            raise ValueError(f"the key `{key}` is there twice. Write a list: `{{{key!r}: [..., ...]}}`")
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, (list, tuple)) or any(not isinstance(v, str) for v in values):
            raise TypeError(f"the value of `{key}` has to be a `str`, or a list with one for each line, not `{value!r}`")
        all[key] = tuple(map(one_line, values))
    return all


def written(function: str, lines: dict[str, tuple[str, ...]]) -> Given:
    text, entries = [f"place {function} on G:"], [None]
    for key, all in lines.items():
        before = f"  {one_line(key)}{' ' if key.endswith('->') else ': '}"
        for value in all:
            text.append(before + value)
            shown = f'"{key}": "{value}"'
            entries.append(Entry(shown, ((3, len(key), 2), (len(before) + 1, len(value), len(key) + 6)), key, value))
    return Given("\n".join(text) + "\n", "<placement>", tuple(entries), Caller.here())
