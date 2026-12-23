"""A compiled model, and the texts besides the model that it is made from."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .. import _native
from ..errors import Place, Problem, shown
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
    """What to write in the placement to say the same. `None` if no line can say it."""
    note: Problem = field(repr=False)
    """The same in words, at the step that needs it."""

    @staticmethod
    def of(g: _native.Gathered, note: Problem) -> Gathered:
        return Gathered(g.value, tuple(g.axes), tuple(g.levels), g.received, g.held, g.at_most, g.repeated, g.line, note)

    def __str__(self) -> str:
        return str(self.note)


@dataclass(frozen=True)
class System:
    """A program for all devices: a system IR file."""

    text: str = field(repr=False)
    warnings: tuple[Problem, ...] = ()
    """What is probably a mistake in the model or the placement."""
    gathers: tuple[Gathered, ...] = ()
    """What is gathered in the middle of the program, although the placement does not say so."""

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
        return Running(self.text, joined(first, more), carry, limit, device_programs)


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
