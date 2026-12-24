"""A compiled model, and the texts besides the model that it is made from."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .. import _native
from .._hardware import Hardware, given, origin
from ..errors import Problem
from ..running import Running, Value, joined


@dataclass(frozen=True)
class Gathered:
    """A value that every device gets all of, along some axes, because a step cannot read its pieces.

    The placement does not say so, and `str` says it in a sentence."""

    value: str
    """As the program with one computation in each line calls it."""
    axes: tuple[str, ...]
    levels: tuple[str, ...]
    """Over which it is gathered, in this order."""
    received: int
    """The bytes that one device gets from others."""
    held: int
    """The bytes that it has of the value after that."""
    at_most: bool
    """A size is known only when the program starts, so these are the most that it can be."""
    repeated: bool
    """Every layer of a `repeat` does this."""
    line: str | None
    """What to write in the placement to say the same: `"x ->": "whole"` for a dictionary, and `x → whole` for a text. `None` if no line
    can say it."""
    less: str | None
    """What to write instead so that a device receives fewer bytes, and nothing else in the plan changes: `"x -> chip": "tok"`. `None` if that
    is not known. `str` says how many bytes."""
    note: Problem = field(repr=False)
    """The same in words, at the step that needs it."""

    @staticmethod
    def of(g: _native.Gathered, written: Callable[[str, str], str], note: Problem) -> Gathered:
        line, less = (written(*words) if words else None for words in (g.line, g.less))
        return Gathered(g.value, tuple(g.axes), tuple(g.levels), g.received, g.held, g.at_most, g.repeated, line, less, note)

    def __str__(self) -> str:
        return str(self.note)


@dataclass(frozen=True)
class System:
    """A program for all devices: a plan."""

    text: str = field(repr=False)
    warnings: tuple[Problem, ...] = ()
    """What is probably a mistake in the model or the placement."""
    gathers: tuple[Gathered, ...] = ()
    """What is gathered in the middle of the program, although the placement does not say so."""
    _name: str = field(default="plan", repr=False, compare=False)
    """That of the model."""
    _names: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)
    """The inputs that the model and the plan call differently: `("p.gate", "p_gate")`."""

    def show(self, path: str | os.PathLike[str], *, hardware: Hardware | os.PathLike[str] | None = None) -> None:
        """Writes a page that shows what every device has, and when it does what. A browser opens it.

        With `hardware`, a bar is as long as the time that `moonlet.cost.estimate` gives for its line, and else only the order is known. A
        `Path` is a file with the constants. The inputs are on the devices already.

        If the plan cannot be drawn, because it is too long for example, or a line has no time, this raises `ValueError`."""
        path = Path(path)
        if path.suffix != ".html":
            raise ValueError(f"the name of a page has to end in .html, or a browser shows its text: {str(path)!r}")
        speeds = None if hardware is None else (origin(hardware), given(hardware).constants())
        path.write_text(_native.page(self._name, self.text, speeds), encoding="utf-8", newline="\n")

    def save(self, path: str | os.PathLike[str]) -> None:
        # the same bytes on every system
        Path(path).write_text(self.text, encoding="utf-8", newline="\n")

    def start(
        self,
        first: Mapping[str, Value] | None = None,
        /,
        *,
        carry: Mapping[str, str] | None = None,
        limit: float = 30,
        device_programs: Mapping[str, str | os.PathLike[str]] | None = None,
        **more: Value,
    ) -> Running:
        """Starts a process on this computer for each device, which computes on the CPU if `device_programs` does not say otherwise. They wait for `Running.run`.

            with system.start(weights, kc=zeros, vc=zeros) as p:
                for t, x in enumerate(tokens):
                    y = p.run(x=x, slot=[t])

        The inputs that are given here stay on the devices, and every run has them, such as weights. A result `kc.new` stays there
        too, and is the input `kc` of the next run. If the names are others, `carry` says all such pairs, as in `{"k": "kc"}` for the
        result `k` and the input `kc`; `{}` is none. These inputs need a first value here.

        `device_programs` has the program to start for a kind of device, as in `{"chip": "./my-device"}`. It is the option
        `--device-program` of `moonlet run`. If it cannot compute an instruction, this raises
        `RuntimeError`, or the first run does if the instruction has an axis that is `UpTo`.

        `limit` is how many seconds the devices may take to start. What is wrong with the inputs is found before that, and raises
        `ValueError` or `TypeError`."""
        return Running(self.text, joined(first, more), carry, limit, device_programs, self._names)
