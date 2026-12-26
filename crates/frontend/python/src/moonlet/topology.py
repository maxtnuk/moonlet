"""Which devices there are, and what joins them."""

import os
import re
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Literal

from . import _native, _new_python  # noqa: F401
from ._given import Entry, Given, one_line
from .errors import ModelError, Place, Problem, at_the_call, near, shown

__all__ = ["Topology"]


@dataclass(frozen=True, init=False, repr=False)
class Topology:
    """The devices of a machine. `print` shows it as in a file `.topo.moonlet`.

        Topology("chip").group("node", 4, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)

    First comes the name of what computes. Each `group` joins what the one before it made, so these are 4 chips in a node, and 2 nodes
    in a rack. Every call gives a new topology and leaves the old one as it is.

    `edge` and `element` add links beyond that. Memories and groups that differ need a text: `Topology.of(Path("a.topo.moonlet"))`.
    What is wrong raises `ModelError`, at the call that is wrong."""

    _given: Given
    _calls: str = field(compare=False)
    """The Python that makes it."""
    _levels: tuple[str, ...] = field(compare=False)
    """The device and the groups, from the inside out."""
    _joined: bool = field(compare=False)
    """It has edges or elements."""

    @at_the_call
    def __init__(self, device: str, /) -> None:
        call = Call("Topology").word("level ", device).then(" device")
        given = Given(call.line + "\n", "<topology>", (call.entry,))
        call.check(given.name)
        read(given)
        self._set(given, call.shown, (device,), False)

    @classmethod
    @at_the_call
    def of(cls, what: Topology | str | os.PathLike[str]) -> Topology:
        """A topology that is written as a text. A `Path` is a file, a `str` is the text itself."""
        if isinstance(what, Topology):
            return what
        given = Given.of(what, "topology")
        levels, joined = read(given)
        if not levels:
            raise ModelError([Problem(f"{shown(given.name)}: no level groups the devices")])
        made = cls.__new__(cls)
        made._set(given, f"Topology.of({given.text!r})", levels, joined)
        return made

    @at_the_call
    def group(
        self,
        name: str,
        count: int,
        link: str,
        /,
        *,
        bw: float | None = None,
        shape: Literal["ring", "line", "full"] | None = None,
    ) -> Topology:
        """Joins `count` devices, or `count` groups of the call before, to one `name`.

            Topology("chip").group("node", 4, "nvswitch", bw=900)

        `link` is the kind of link between them. The names are yours. `bw` is what a link carries in each direction, in GB/s. Without a
        `shape` there is a switch, and with one the members are joined directly: `"ring"`, `"line"`, or `"full"`, each with each."""
        if not isinstance(count, int):
            raise TypeError(f"the count of {name} has to be an int, not {count!r}")
        call = Call(".group").word("level ", name).number(f" = {self._levels[-1]} × ", str(count)).word("  ", link).bandwidth(bw)
        if shape is not None:
            call.word("  ", shape, key="shape")
            if shape not in ("ring", "line", "full"):
                call.refuse('a shape is "ring", "line" or "full"')
        if name in self._levels:
            call.refuse(f"there is a {name} already, and every group needs its own name", whole=True)
        if self._joined:
            advice = "in a larger group, every device has one more number, and the edges and elements have to name it"
            call.refuse("a group comes before all edges and elements", advice, whole=True)
        return self._add(call)

    @at_the_call
    def edge(self, a: str, b: str, link: str, /, *, bw: float | None = None, replace: str | None = None) -> Topology:
        """Joins two devices, or a device and an element, with a link of their own.

            Topology("chip").group("node", 4, "pcie", bw=64).edge("chip[0]", "chip[1]", "nvlink", bw=900)

        A device is named by its numbers, the outermost first and without that of the last group, which is there only once. If the nodes
        are in a rack, `"chip[1, 0]"` is chip 0 of node 1. A letter is every number: `edge("chip[n, 0]", "chip[n, 1]", "nvlink")` is
        a link in each node, and `c/2` is half of `c`, rounded down.

        The compiler uses these links if they are faster than those of the group. For that, both need a `bw`.

        `replace` is a level whose own links are not there."""
        call = Call(".edge").end("edge ", a).end(" — ", b).word("  ", link).bandwidth(bw)
        if replace is not None:
            call.word("  replace ", replace, key="replace")
        return self._add(call, near(replace, self._levels[1:]) if replace is not None and replace not in self._levels else ())

    @at_the_call
    def element(self, name: str, kind: str, /) -> Topology:
        """Adds what no group has, such as a network card that `edge` can join with devices.

            .element("nic[n, 0..1]", "nic")

        This is two of them in each node. The kind `"device"` says that it computes, as a CPU does."""
        return self._add(Call(".element").end("element ", name).word(" ", kind))

    def _add(self, call: Call, help: tuple[str, ...] = ()) -> Topology:
        if not call.shown.startswith(".group") and len(self._levels) == 1:
            call.refuse("there is no group yet", "begin with .group(…), which joins the devices", whole=True)
        call.check(self._given.name)
        text = self.text if self.text.endswith("\n") else self.text + "\n"
        entries = self._given.entries or (None,) * text.count("\n")
        given = Given(f"{text}{call.line}\n", self._given.name, (*entries, call.entry))
        levels, joined = read(given, call, help)
        made = type(self).__new__(type(self))
        made._set(given, self._calls + call.shown, levels, joined)
        return made

    def _set(self, given: Given, calls: str, levels: tuple[str, ...], joined: bool) -> None:
        for name, value in (("_given", given), ("_calls", calls), ("_levels", levels), ("_joined", joined)):
            object.__setattr__(self, name, value)

    def complete(self) -> Topology:
        """This topology itself, or `ModelError` if no group joins the devices yet."""
        if len(self._levels) == 1 and self._given.entries and (entry := self._given.entries[0]):
            help = f'add .group("node", 2, "link") for two of {self._levels[0]}, or with a 1 for a single one'
            raise ModelError([Problem("there is no group that joins the devices", entry.all(self._given.name), (help,))])
        return self

    @property
    def text(self) -> str:
        return self._given.text

    def save(self, path: str | os.PathLike[str]) -> None:
        self._given.save(path)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self._calls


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
        return Entry(self.shown, tuple(self._same))

    def then(self, text: str) -> Call:
        self.line += text
        return self

    def word(self, before: str, value: str, *, key: str = "") -> Call:
        """The next argument, which comes after `before` in the line."""
        self._add(before, one_line(string(value)), key, '"')
        if not value or re.search(r"\s", value):
            self.refuse(f"{value!r} is not one word")
        return self

    def end(self, before: str, value: str) -> Call:
        """`chip[n,0]`, which is written as `chip[n, 0]`."""
        text = one_line(re.sub(r"\s*([\[\],/]|\.\.)\s*", r"\1", string(value)).strip())
        self._add(before, text.replace(",", ", "), "", '"')
        if not text or re.search(r"\s", text):
            self.refuse(f"{value!r} is not written like chip[n, 0]")
        return self

    def number(self, before: str, text: str, *, key: str = "") -> Call:
        self._add(before, text, key, "")
        return self

    def bandwidth(self, bw: float | None) -> Call:
        if isinstance(bw, str):
            raise TypeError(f"bw has to be a number, not {bw!r}")
        return self if bw is None else self.number(" bw=", plain(bw), key="bw")

    def _add(self, before: str, text: str, key: str, quote: str) -> None:
        self.line += before
        self._python += ("" if self._python.endswith("(") else ", ") + (f"{key}=" if key else "") + quote
        self._same.append((len(self.line) + 1, len(text), len(self._python) + 1))
        self.line += text
        self._python += text + quote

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
        message = wrong.message.removesuffix(f": {call.line}")
        problem = Problem(message, call.entry.all(given.name))
    raise ModelError([replace(problem, help=(*problem.help, *help))])


def string(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{value!r} has to be a str")
    return value


def plain(n: float) -> str:
    """`900.0` → `900`, `1e-7` → `0.0000001`: a topology has no exponents."""
    text = f"{Decimal(str(n)):f}"
    return text.rstrip("0").rstrip(".") if "." in text else text
