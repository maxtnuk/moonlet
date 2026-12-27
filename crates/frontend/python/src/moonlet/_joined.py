"""What `Topology.edges` and `Topology.add` add to the text, from numbers and tuples."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from math import prod
from operator import index
from types import EllipsisType

from . import _native
from ._words import near

type Device = int | str | EllipsisType | tuple[int | str | EllipsisType, ...]
"""A device or an element: `0`, `(1, 0)`, `(..., 0)`, `"sw"`, `("nic", 1, 0)`."""

type Numbers = tuple[int, ...]

EVERY = "for every group, write `...` before the other numbers: `(..., 0)`"


class Wrong(Exception):
    """A mistake in the pair with this number, or in one end of it: 0 or 1."""

    pair = 0
    end: int | None = None

    def __init__(self, message: str, *help: str) -> None:
        super().__init__(message)
        self.message, self.help = message, help


@dataclass(frozen=True)
class Kind:
    """All that has one name."""

    name: str
    """Empty for the devices."""
    counted: tuple[str, ...]
    """What its numbers count: `("node", "chip")`."""
    groups: int
    """How many of these are numbers of groups, which `...` can stand for."""
    all: frozenset[Numbers]
    """With the numbers in the text."""
    alone: bool = False
    """There is only one, and it has no number: `"cpu"`, which is `cpu[0]` in the text."""

    def text(self, numbers: Numbers) -> str:
        return shown((self.name, *numbers) if self.name else numbers)

    def example(self) -> str:
        first = self.text((0,) * len(self.counted))
        if self.alone:
            return f"there is only one: write `{first}`"
        return f"write `{first}`" + ("" if self.name else f" for {' of '.join(f'{c} 0' for c in reversed(self.counted))}")

    def last(self) -> str:
        return f"the last one is `{self.text(max(self.all))}`"


@dataclass(frozen=True)
class End:
    """One end of an edge, or that of several edges: `(..., 0)` has one `open` number and the numbers `(0,)`."""

    kind: Kind
    open: int
    numbers: Numbers

    def at(self, groups: Numbers) -> Numbers:
        return (*groups[: self.open], *self.numbers)

    def line(self, device: str, groups: Numbers, letters: dict[int, str]) -> str:
        first = [letters.get(i) or str(groups[i]) for i in range(self.open)]
        return f"{self.kind.name or device}[{', '.join([*first, *map(str, self.numbers)])}]"


@dataclass(frozen=True)
class Joinable:
    """What the edges of a topology can join."""

    device: str
    counted: tuple[str, ...]
    """What the numbers of a device count: `("node", "chip")`."""
    kinds: dict[str, Kind]
    """The devices have an empty name."""

    @staticmethod
    def of(text: str, device: str, made: dict[str, tuple[int, bool]]) -> Joinable:
        """`made`: how many numbers of groups the elements have that Python added, and which have no number, since the text does not say it."""
        counted, all = _native.joinable(text)
        kinds = {}
        for name, groups, numbers in all:
            groups, alone = made.get(name, (groups, False))
            more = 0 if alone else len(numbers[0]) - groups
            words = (*counted[:groups], *(["number"] if more == 1 else [f"number {i + 1}" for i in range(more)]))
            key = "" if name == device else name
            kinds[key] = Kind(key, words, groups, frozenset(map(tuple, numbers)), alone)
        return Joinable(device, tuple(counted), kinds)

    @property
    def letters(self) -> dict[int, str]:
        """In a text, `c` is every device of a group, and `n` every group just above. Groups further out have no letter."""
        n = len(self.counted)
        return {n - 1: "c", n - 2: "n"}

    def edges(self, pairs: Iterable[object]) -> list[list[str]]:
        """The beginnings of the lines of each pair: `edge chip[n, 0] — chip[n, 1]`. They are two if `n` is a node and there are two racks."""
        seen: dict[frozenset[tuple[str, Numbers]], str] = {}
        lines = []
        for i, pair in enumerate(pairs):
            try:
                lines.append(self.edge(pair, seen))
            except Wrong as e:
                e.pair = i
                raise
        return lines

    def edge(self, pair: object, seen: dict[frozenset[tuple[str, Numbers]], str]) -> list[str]:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise Wrong(f"`{shown(pair)}` is not a pair of devices", "write a list of pairs, such as `[(0, 1), (2, 3)]`")
        a, b = (self.end(d, i) for i, d in enumerate(pair))
        wide = a if a.open >= b.open else b
        groups = sorted({x[: wide.open] for x in wide.kind.all})
        # groups can differ in size, and then only some have both
        groups = [g for g in groups if a.at(g) in a.kind.all and b.at(g) in b.kind.all]
        if not groups:
            raise Wrong("no group has both of these")
        for g in groups:
            x, y = (a.kind.name, a.at(g)), (b.kind.name, b.at(g))
            if x == y:
                raise Wrong(f"this joins `{a.kind.text(a.at(g))}` with itself")
            if first := seen.get(frozenset((x, y))):
                same = f"`{a.kind.text(a.at(g))}` and `{b.kind.text(b.at(g))}`"
                raise Wrong(
                    f"{same} are joined already, by `{first}`",
                    "leave one out: the order in a pair says nothing, and a second link is not counted",
                )
            seen[frozenset((x, y))] = shown(pair)
        # only the groups further out than those with a letter are written one by one
        out = max(0, min(wide.open, len(self.counted) - 2))
        each = dict.fromkeys(g[:out] for g in groups)
        return [f"edge {a.line(self.device, g, self.letters)} — {b.line(self.device, g, self.letters)}" for g in each]

    def end(self, device: object, end: int) -> End:
        try:
            return self._end(device)
        except Wrong as e:
            e.end = end
            raise

    def _end(self, device: object) -> End:
        parts = device if isinstance(device, tuple) else (device,)
        name = parts[0] if parts and isinstance(parts[0], str) else ""
        kind = self.kinds.get(name) or self._no_kind(name, parts)
        given = parts[1:] if name else parts
        numbers = tuple(number(x) for i, x in enumerate(given) if i or x is not ...)
        open = len(kind.counted) - len(numbers)
        if open < 0 or open and given[:1] != (...,):
            if not kind.counted:
                raise Wrong(f"`{name}` has no number", kind.example())
            what = f"`{name}`" if name else "a device here"
            words = ", ".join([*([f'"{name}"'] if name else []), *kind.counted])
            if name or len(kind.counted) > 1:
                words = f"({words})"
            raise Wrong(f"{what} needs {_numbers(len(kind.counted))}, `{words}`, not {len(numbers)}", kind.example())
        if open > kind.groups:
            own = (0,) * (len(kind.counted) - kind.groups)
            every = f"write `{shown((name, ..., *own))}` for number 0 of every {self.counted[kind.groups - 1]}" if kind.groups else ""
            raise Wrong(
                f"`...` stands for the numbers of groups, and `{name}` has another one",
                every or f"write every number: `{shown((name, *own))}`",
            )
        if kind.alone:
            numbers = (0,)
        if any(n < 0 for n in numbers):
            raise Wrong(f"there is no `{shown(device)}`: numbers begin at 0", kind.last())
        if not (any(x[len(x) - len(numbers) :] == numbers for x in kind.all) if open else numbers in kind.all):
            raise Wrong(f"there is no `{shown(device)}`", kind.last())
        return End(kind, open, numbers)

    def _no_kind(self, name: str, parts: tuple[object, ...]) -> Kind:
        if "[" in name:
            help = self._from_text(name) or self.kinds[""].example()
            raise Wrong(f"a device is written with numbers, not as `{name}`", help)
        if name == self.device:
            rest = parts[1:]
            raise Wrong(f"a `{name}` is written without its name", f"write `{shown(rest)}`" if rest else self.kinds[""].example())
        if name in ("n", "c"):
            raise Wrong(f"`{shown(name)}` is not a number", EVERY)
        names = [n for n in self.kinds if n and not n.startswith("sw.")]
        raise Wrong(f"there is no `{name}`", *(near(name, names) or (f"add it first: `.add({shown(name)}, …)`",)))

    def _from_text(self, name: str) -> str | None:
        """How to write `chip[n, 0]`, or nothing if it is not known."""
        m = re.fullmatch(r"([\w.]+)\[((?:n,|c,)*)((?:n|c|\d+)(?:,\d+)*)\]", re.sub(r"\s", "", name))
        if not m:
            return None
        words = [x for x in (m[2] + m[3]).split(",") if x]
        numbers = [int(x) for x in words if x.isdigit()]
        device = (*([] if m[1] == self.device else [m[1]]), *([...] if len(numbers) < len(words) else []), *numbers)
        try:
            self._end(device)
        except Wrong:
            return None
        return f"write `{shown(device)}`"

    def elements(self, name: str, count: int | None, per: str | None, levels: tuple[str, ...]) -> tuple[list[str], int]:
        """`nic[n, 0..1]`, and how many of the numbers are those of groups. Several if the groups differ in size."""
        # the outermost group is there only once and has no number
        groups = 0 if per is None or per == levels[-1] else self.counted.index(per) + 1 if per in self.counted else None
        if groups is None:
            raise Wrong(f"there is no level `{per}`", *(near(str(per), levels) or (f"there is {', '.join(f'`{x}`' for x in levels)}",)))
        own = [] if count is None and groups else [_range(count or 1)]
        each = sorted({x[:groups] for x in self.kinds[""].all})
        sizes = [max(at) + 1 for at in zip(*each, strict=True)]
        if len(each) == prod(sizes):
            written = [[self.letters.get(i) or _range(n) for i, n in enumerate(sizes)]]
        else:
            inner: dict[Numbers, int] = {}
            for x in each:
                inner[x[:-1]] = x[-1] + 1
            written = [[*map(str, outer), _range(n)] for outer, n in inner.items()]
        return [f"{name}[{', '.join([*w, *own])}]" for w in written], groups


def in_words(name: str, kind: str, level: str) -> str:
    """How to add the elements `nic[n, 0..1]` of a text."""
    m = re.fullmatch(r"([\w.]+)\[(n)?,?(?:0\.\.(\d+))?\]", re.sub(r"\s", "", name))
    if not m or not (m[2] or m[3]):
        return "write how many there are as `count=2`, and for so many in each group its level, as `per=`"
    more = (f", count={int(m[3]) + 1}" if m[3] else "") + (f", per={shown(level)}" if m[2] else "")
    return f"write `.add({shown(m[1])}, {shown(kind)}{more})`"


def number(x: object) -> int:
    if x is ...:
        raise Wrong(
            "`...` can only be the first number", "write a pair for each group instead: `[((0, n, 0), (0, n, 1)) for n in range(4)]`"
        )
    try:
        if not isinstance(x, bool):
            return index(x)  # ty: ignore[invalid-argument-type]
    except TypeError:
        pass
    help = EVERY if isinstance(x, str) and x in ("n", "c") else "a device is `0`, or `(1, 0)` with several groups"
    raise Wrong(f"`{shown(x)}` is not a number", help)


def shown(x: object) -> str:
    """As in Python, but `3` for `(3,)`, and NumPy's `np.int64(3)`."""
    if isinstance(x, tuple):
        inner = [shown(y) for y in x]
        return inner[0] if len(inner) == 1 else f"({', '.join(inner)})"
    if isinstance(x, str):
        return json.dumps(x, ensure_ascii=False)
    if x is ...:
        return "..."
    try:
        return repr(x) if isinstance(x, bool) else str(index(x))  # ty: ignore[invalid-argument-type]
    except TypeError:
        return " ".join(repr(x).split())


def _range(n: int) -> str:
    return "0" if n == 1 else f"0..{n - 1}"


def _numbers(n: int) -> str:
    return f"{n} number{'s' if n != 1 else ''}"
