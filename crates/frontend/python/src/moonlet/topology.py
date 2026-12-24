"""Which devices there are, and what joins them."""

import os
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from . import _native
from ._given import Entry, Given, one_line
from .errors import ModelError

__all__ = ["Level", "Topology"]


@dataclass(frozen=True, repr=False)
class Level:
    """A group of `count` devices, or of groups of the level before, and the links that join them."""

    count: int
    link: str
    """The kind of link. The name is yours, such as `nvswitch`."""
    bw: float | None = None
    """What a link carries in each direction, in GB/s."""
    shape: Literal["ring", "line", "full"] | None = None
    """How the members are joined if there is no switch."""

    def __repr__(self) -> str:
        more = [f", {name}={value!r}" for name, value in (("bw", self.bw), ("shape", self.shape)) if value is not None]
        return f"Level({self.count!r}, {self.link!r}{''.join(more)})"

    def __str__(self) -> str:
        """`2  nvswitch bw=900`, as in the line of a topology."""
        return f"{self.count}  {self.link}{'' if self.bw is None else f' bw={plain(self.bw)}'}{f'  {self.shape}' if self.shape else ''}"


@dataclass(frozen=True, init=False, repr=False)
class Topology:
    """The devices of a machine. `print` shows it as in a file `.topo.moonlet`.

        Topology("chip", node=Level(2, "nvswitch", bw=900), rack=Level(2, "ib", bw=50))

    First comes the name of what computes, and then the levels from the inside out. Single links, memories and groups that differ need a
    text: `Topology.of(Path("a.topo.moonlet"))`. What is wrong raises `ModelError`."""

    _given: Given
    _levels: tuple[str, tuple[tuple[str, Level], ...]] | None = field(compare=False)

    def __init__(self, device: str, /, **levels: Level) -> None:
        lines, entries, below = [f"level {device} device"], [Entry(repr(device))], device
        for name, level in levels.items():
            if not isinstance(level, Level):
                raise TypeError(f"{name} has to be a Level, such as Level(2, 'nvswitch', bw=900), not {level!r}")
            lines.append(f"level {name} = {below} × {level}")
            entries.append(Entry(f"{name}={level!r}"))
            below = name
        text = "".join(one_line(line) + "\n" for line in lines)
        self._set(Given(text, "<topology>", tuple(entries)), (device, tuple(levels.items())))

    @classmethod
    def of(cls, what: Topology | str | os.PathLike[str]) -> Topology:
        """One that is written as a text. A `Path` is a file, a `str` is the text itself."""
        if isinstance(what, Topology):
            return what
        made = cls.__new__(cls)
        made._set(Given.of(what, "topology"), None)
        return made

    def _set(self, given: Given, levels: tuple[str, tuple[tuple[str, Level], ...]] | None) -> None:
        if wrong := _native.wrong_topology(given.text):
            raise ModelError([given.problem(wrong)])
        object.__setattr__(self, "_given", given)
        object.__setattr__(self, "_levels", levels)

    @property
    def text(self) -> str:
        return self._given.text

    def save(self, path: str | os.PathLike[str]) -> None:
        self._given.save(path)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        if not self._levels:
            return f"Topology.of({self.text!r})"
        device, levels = self._levels
        return f"Topology({', '.join([repr(device), *(f'{name}={level!r}' for name, level in levels)])})"


def plain(n: float) -> str:
    """`900.0` → `900`, `1e-7` → `0.0000001`: a topology has no exponents."""
    text = f"{Decimal(repr(n)):f}"
    return text.rstrip("0").rstrip(".") if "." in text else text
