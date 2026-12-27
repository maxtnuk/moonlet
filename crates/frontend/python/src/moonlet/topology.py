"""Which devices there are, and what joins them."""

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from . import _native, _new_python  # noqa: F401
from ._at_call import at_the_call
from ._from_python import Call, read
from ._given import Entry, Given
from ._joined import Device, Joinable, Wrong, in_words
from ._joined import shown as shown_device
from ._save import save
from ._words import near, shown
from .errors import ModelError, Place, Problem

__all__ = ["Topology"]


@dataclass(frozen=True, init=False, repr=False)
class Topology:
    """The devices of a machine. `print` shows it as in a file `.topo.moonlet`.

        Topology("chip").group("node", 4, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)

    First comes the name of what computes. Each `group` joins what the one before it made, so these are 4 chips in a node, and 2 nodes
    in a rack. Every call gives a new topology and leaves the old one as it is.

    `edges` adds links beyond that, and `add` what they go through. Memories and groups that differ need a text: `Topology.of(Path("a.topo.moonlet"))`.
    What is wrong raises `ModelError`, at the call that is wrong."""

    _given: Given
    _calls: str = field(compare=False)
    """The Python that makes it."""
    _levels: tuple[str, ...] = field(compare=False)
    """The device and the groups, from the inside out."""
    _joined: bool = field(compare=False)
    """It has edges or elements."""
    _made: dict[str, tuple[int, bool]] = field(compare=False)
    """What `add` made: how many of its numbers are those of groups, and whether it has no number. The text does not say it."""

    @at_the_call
    def __init__(self, device: str, /) -> None:
        call = Call("Topology").word("level ", device).then(" device")
        given = Given(call.line + "\n", "<topology>", (call.entry,))
        call.check(given.name)
        read(given)
        self._set(given, call.shown, (device,), False, {})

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
        made._set(given, f"Topology.of({given.text!r})", levels, joined, {})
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
            raise TypeError(f"the count of `{name}` has to be an `int`, not `{count!r}`")
        call = Call(".group").word("level ", name).number(f" = {self._levels[-1]} × ", str(count)).word("  ", link).bandwidth(bw)
        if shape is not None:
            call.word("  ", shape, key="shape")
            if shape not in ("ring", "line", "full"):
                call.refuse('a shape is `"ring"`, `"line"` or `"full"`')
        if name in self._levels:
            call.refuse(f"there is a `{name}` already, and every group needs its own name", whole=True)
        if self._joined:
            advice = "in a larger group, every device has one more number, and the edges have to name it"
            call.refuse("a group comes before all edges and what `.add` adds", advice, whole=True)
        return self._add(call)

    @at_the_call
    def edges(
        self, pairs: Iterable[tuple[Device, Device]], link: str, /, *, bw: float | None = None, replace: str | None = None
    ) -> Topology:
        """Joins the two devices of each pair with a link of their own. The order in a pair says nothing.

            Topology("chip").group("node", 4, "pcie", bw=64).edges([(0, 1), (2, 3)], "nvlink", bw=900)

        A device is its number. With several groups it is a tuple, the outermost first and without the last group, which is there only
        once: if the nodes are in a rack, `(1, 0)` is chip 0 of node 1. `...` in front stands for every group, and in both devices for the
        same one: `((..., 0), (..., 1))` is a link in each node. What `add` made has its name in front: `("nic", 1, 0)`.

        The compiler uses these links if they are faster than those of the group. For that, both need a `bw`.

        `replace` is a level whose own links are not there."""
        if isinstance(pairs, str) or not isinstance(pairs, Iterable):
            raise TypeError(f"the edges have to be a list of pairs, such as `[(0, 1)]`, not `{pairs!r}`")
        pairs = list(pairs)
        texts = [f"({', '.join(map(shown_device, p))})" if isinstance(p, tuple) and len(p) == 2 else shown_device(p) for p in pairs]

        def call(list: str) -> Call:
            made = Call(".edges").only(list).word("  ", link).bandwidth(bw)
            return made if replace is None else made.word("  replace ", replace, key="replace")

        whole = f"[{', '.join(texts)}]"
        short = len(whole) <= 70

        def about(i: int) -> tuple[Call, int]:
            """The call with the pair `i`, and in which column this begins."""
            before = "[" + (", ".join([*texts[:i], ""]) if short else "…, " if i else "")
            return call(whole if short else before + texts[i] + ("]" if i + 1 == len(texts) else ", …]")), len(".edges(" + before) + 1

        all = call(whole if short else f"[{texts[0]}, …]")
        self._need_group(all)
        if not pairs:
            all.refuse("there are no pairs", "write at least one, or leave out the call", whole=True)
        all.check(self._given.name)
        try:
            lines = self._joinable().edges(pairs)
        except Wrong as e:
            made, start = about(e.pair)
            size = len(texts[e.pair])
            if e.end is not None:
                ends = [shown_device(d) for d in pairs[e.pair]]
                start, size = start + 1 + (len(ends[0]) + 2) * e.end, len(ends[e.end])
            help = e.help if short else (*e.help, f"it is pair {e.pair + 1} of {len(pairs)}")
            raise ModelError([Problem(e.message, Place(self._given.name, 0, start, start + size, made.shown), help)]) from None
        new = [(front + made.line, made.after(front)) for i, fronts in enumerate(lines) for made in [about(i)[0]] for front in fronts]
        help = near(replace, self._levels[1:]) if replace is not None and replace not in self._levels else ()
        return self._add(all, new, help, shown=call(whole).shown)

    @at_the_call
    def add(self, name: str, kind: str, /, *, count: int | None = None, per: str | None = None) -> Topology:
        """Adds what links go through, such as a switch or a network card. Most machines need only groups, which have their switches.

            four.add("sw", "switch", count=2).edges([(c, ("sw", c // 2)) for c in range(4)], "nvlink", bw=900)

        `edges` joins it with devices. Without a `count` there is one, `"sw"`, and with it they have numbers: `("sw", 0)`. `per` is a level
        of which each group gets its own: with `per="node"`, `("nic", 1)` is that of node 1, and with a `count` too, `("nic", 1, 0)` is the
        first of them. The kind `"device"` says that it computes, as a CPU does."""
        if count is not None and (not isinstance(count, int) or isinstance(count, bool)):
            raise TypeError(f"the count of `{name}` has to be an `int`, not `{count!r}`")

        def call(numbers: str) -> Call:
            made = Call(".add").then("element ").word("", name).then(numbers).word(" ", kind)
            if count is not None:
                made.only(str(count), key="count")
            return made if per is None else made.only(shown_device(per), key="per")

        plain = call("")
        self._need_group(plain)
        if "[" in name:
            start = len('.add("') + 1
            place = Place(self._given.name, 0, start, start + len(name), plain.shown)
            raise ModelError([Problem(f"`{name}` is not a name", place, (in_words(name, kind, self._levels[1]),))])
        plain.check(self._given.name)
        if count is not None and count < 1:
            plain.refuse("a count must be 1 or more", whole=True)
        have = self._joinable()
        if name in have.kinds:
            plain.refuse(f"there is a `{name}` already", "for several, write `count=`", whole=True)
        plain.check(self._given.name)
        try:
            each, groups = have.elements(name, count, per, self._levels)
        except Wrong as e:
            start = len(plain.shown) - len(shown_device(per))
            raise ModelError([Problem(e.message, Place(self._given.name, 0, start, len(plain.shown), plain.shown), e.help)]) from None
        calls = [call(e.removeprefix(name)) for e in each]
        return self._add(plain, [(c.line, c.entry) for c in calls], made={name: (groups, count is None and not groups)})

    def _need_group(self, call: Call) -> None:
        if len(self._levels) == 1:
            call.refuse("there is no group yet", "begin with `.group(…)`, which joins the devices", whole=True)
            call.check(self._given.name)

    def _joinable(self) -> Joinable:
        return Joinable.of(self.text, self._levels[0], self._made)

    def _add(
        self,
        call: Call,
        lines: Sequence[tuple[str, Entry]] = (),
        help: tuple[str, ...] = (),
        *,
        shown: str = "",
        made: Mapping[str, tuple[int, bool]] = MappingProxyType({}),
    ) -> Topology:
        """With the `lines` of a call, or the one that it has itself. `shown` is the call if `call` is a shorter form."""
        call.check(self._given.name)
        lines = lines or [(call.line, call.entry)]
        text = self.text if self.text.endswith("\n") else self.text + "\n"
        entries = self._given.entries or (None,) * text.count("\n")
        given = Given(text + "".join(f"{line}\n" for line, _ in lines), self._given.name, (*entries, *(e for _, e in lines)))
        levels, joined = read(given, call, help)
        new = type(self).__new__(type(self))
        new._set(given, self._calls + (shown or call.shown), levels, joined, {**self._made, **made})
        return new

    def _set(self, given: Given, calls: str, levels: tuple[str, ...], joined: bool, made: dict[str, tuple[int, bool]]) -> None:
        for name, value in (("_given", given), ("_calls", calls), ("_levels", levels), ("_joined", joined), ("_made", made)):
            object.__setattr__(self, name, value)

    def _complete(self) -> Topology:
        """This topology itself, or `ModelError` if no group joins the devices yet."""
        if len(self._levels) == 1 and self._given.entries and (entry := self._given.entries[0]):
            help = f'add `.group("node", 2, "link")` for two of `{self._levels[0]}`, or with a 1 for a single one'
            raise ModelError([Problem("there is no group that joins the devices", entry.all(self._given.name), (help,))])
        return self

    @property
    def text(self) -> str:
        return self._given.text

    @at_the_call
    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Writes the text to a file, for `Topology.of`. A file with something else stays as it is, and this raises `FileExistsError`.
        `overwrite=True` replaces it."""
        save(self.text, path, overwrite, "topology", "Topology.of({})")

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self._calls
