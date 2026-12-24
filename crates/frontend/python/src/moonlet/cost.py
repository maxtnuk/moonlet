"""How long a plan would take, by an estimate. The plan is not run; `Hardware.measure` runs single operations on random numbers."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from . import _native
from ._measure import Speeds
from ._text import System
from .dtypes import DType

__all__ = ["Estimate", "Exposed", "Hardware", "Span", "Timed", "estimate"]


@dataclass(frozen=True)
class Hardware:
    """How fast the devices and links are, except for the bandwidths, which the topology has. Measure these numbers on your hardware."""

    muls_per_s: float
    """Multiplications per second of one device."""
    memory_bytes_per_s: float
    """Bytes per second that one device reads and writes in its own memory."""
    latency: Mapping[str, float] = field(default_factory=dict, hash=False)
    """Seconds for each kind of link, as the topology calls it: `{"nvswitch": 1e-6}`."""
    bytes_per_s: Mapping[str, float] = field(default_factory=dict, hash=False)
    """For an instruction with a speed of its own, the bytes per second that it reads and writes: `{"softmax": 5e11}`. `load` has no time
    without it, and `softmax`, `silu` and others that are more than multiplications have one that is too short."""
    start: float = 0
    """Seconds that every compute instruction takes besides, however small it is. Links have `latency` instead, and `load` has nothing."""
    _measured: Speeds | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        # copies, so that nobody changes them afterwards
        object.__setattr__(self, "latency", dict(self.latency))
        object.__setattr__(self, "bytes_per_s", dict(self.bytes_per_s))
        if wrong := _native.wrong_constants(self._constants()):
            raise ValueError(wrong)

    @staticmethod
    def of(path: str | os.PathLike[str]) -> Hardware:
        """Reads a file as `moonlet-cost --constants` has it."""
        try:
            return Hardware(*_native.constants(Path(path).read_text(encoding="utf-8")))
        except ValueError as e:
            raise ValueError(f"{os.fspath(path)}: {e}") from None

    @staticmethod
    def measure(device: str = "cuda", *, dtype: DType | str = "f32") -> Hardware:
        """Measures a GPU with PyTorch, in about ten seconds. Other programs should not use it meanwhile.

        `muls_per_s` is that of one element type, and can differ by a factor of four from another one. One device says nothing about links
        and files, so `latency` and `bytes_per_s["load"]` are not there: `dataclasses.replace(hardware, latency={"pcie": 3e-6})` adds one."""
        # here and not above, because nothing else in this module needs PyTorch
        from ._measure_torch import measured  # noqa: PLC0415

        name = dtype.name if isinstance(dtype, DType) else dtype
        s = measured(device, name, date.today().isoformat())
        return Hardware(s.muls_per_s, s.memory_bytes_per_s, {}, s.bytes_per_s, s.start, s)

    @property
    def about(self) -> str:
        """Which GPU `measure` found the numbers on, how and when. Empty if one of them is another one now, and for all other numbers."""
        s = self._measured
        if not s or (s.muls_per_s, s.memory_bytes_per_s, s.start) != (self.muls_per_s, self.memory_bytes_per_s, self.start):
            return ""
        return s.about if s.bytes_per_s.items() <= self.bytes_per_s.items() else ""

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes a file for `Hardware.of` and `moonlet-cost --constants`, with `about` as a comment. One that is there already is replaced."""
        names = {"muls_per_s": self.muls_per_s, "memory_bytes_per_s": self.memory_bytes_per_s, "start": self.start}
        names |= {f"bytes_per_s.{k}": x for k, x in self.bytes_per_s.items()} | {f"latency.{k}": x for k, x in self.latency.items()}
        width = max(map(len, names))
        text = "".join(f"# {line}\n" for line in self.about.splitlines()) + "".join(f"{k:{width}} {_short(x)}\n" for k, x in names.items())
        # a link can have a name here that a file cannot have, such as one with a space
        if _native.constants(text) != self._constants():
            raise ValueError("a file cannot have these names")
        Path(path).write_text(text, encoding="utf-8")

    def _constants(self) -> _native.Constants:
        return self.muls_per_s, self.memory_bytes_per_s, dict(self.latency), dict(self.bytes_per_s), self.start


def _short(x: float) -> str:
    """`5910000000000.0` → `5.91e+12`: as few digits as give the same number."""
    return next(t for digits in range(17) if float(t := f"{x:.{digits}e}") == x)


@dataclass(frozen=True)
class Timed:
    """One instruction."""

    at: str
    """Where it is in the plan: `chip:m1`."""
    kind: str
    """Its name: `matmul`."""
    seconds: float | None
    why: str | None = None
    """Why it has no time. `None` if it has one."""
    rounds: tuple[int, ...] = ()
    """In a loop over pieces, the number of the round, that of the outermost loop first. Every round is an instruction of its own here."""


@dataclass(frozen=True)
class Exposed:
    """A communication in which a device does not compute all the time."""

    at: str
    seconds: float
    """How long it does not compute, on the device where that is longest."""
    why: str
    """What the device waits for, and what it could compute meanwhile."""
    rounds: tuple[int, ...] = ()
    """The rounds that it is in, as in `Timed`."""


@dataclass(frozen=True)
class Span:
    """When some devices run an instruction. The estimated time begins with 0."""

    at: str
    """Which instruction: `chip:m1`."""
    devices: tuple[int, ...]
    """The devices that begin it together and end it together."""
    start: float
    end: float
    rounds: tuple[int, ...] = ()
    """The rounds that it is in, as in `Timed`."""


@dataclass(frozen=True)
class _Lanes:
    seconds: float
    overlapped: float
    hidden: float | None
    exposed: tuple[Exposed, ...]
    one_by_one: tuple[Span, ...]
    together: tuple[Span, ...]


@dataclass(frozen=True)
class Estimate:
    """The estimated times of a plan. If an instruction has no time, all but `known`, `unknown` and `instructions` raise `ValueError`:
    without it the plan would look too fast."""

    instructions: tuple[Timed, ...] = field(repr=False)
    _lanes: _Lanes | None = field(repr=False)

    @property
    def seconds(self) -> float:
        """Until the last device is done, if each does one line after the other. This is what `System.start` does."""
        return self._all().seconds

    @property
    def overlapped(self) -> float:
        """Until the last device is done, if each computes and communicates at the same time, which those of `System.start` do not. The order
        of the lines stays, and each kind of link does one thing at a time."""
        return self._all().overlapped

    @property
    def hidden(self) -> float | None:
        """The part of the time of communication, from 0 to 1, in which the device computes too. `None` if nothing is communicated."""
        return self._all().hidden

    @property
    def exposed(self) -> tuple[Exposed, ...]:
        """The communication that is not hidden, or only in part."""
        return self._all().exposed

    def spans(self, *, overlap: bool) -> tuple[Span, ...]:
        """When every instruction runs, in the order of the plan: with `overlap` as `overlapped` counts, without it as `seconds` does.
        An instruction has several spans if not all of its devices run it at the same time. In a loop, those of every round are there, and with
        `ahead` they overlap."""
        return self._all().together if overlap else self._all().one_by_one

    @property
    def known(self) -> float:
        """The sum of the instructions that have a time."""
        return sum((t.seconds for t in self.instructions if t.seconds is not None), 0.0)

    @property
    def unknown(self) -> tuple[Timed, ...]:
        """The instructions that have no time. `Timed.why` says the reason."""
        return tuple(t for t in self.instructions if t.seconds is None)

    def _all(self) -> _Lanes:
        if self._lanes:
            return self._lanes
        why = dict.fromkeys(f"{t.kind}: {t.why}" for t in self.unknown)
        raise ValueError(
            f"{len(self.unknown)} of {len(self.instructions)} instructions have no time, so the plan has none. {'. '.join(why)}"
        )

    def __str__(self) -> str:
        if not self._lanes:
            return f"{self.known:.3e} s (+ {len(self.unknown)} without a time)"
        hidden = "" if self.hidden is None else f", {self.hidden:.0%} of the communication hidden"
        return f"{self.seconds:.3e} s, overlapped {self.overlapped:.3e} s{hidden}"


def estimate(plan: System, hardware: Hardware | os.PathLike[str], *, loaded: bool = False) -> Estimate:
    """Estimates how long a plan takes, with the model `basic` of `moonlet-cost`. A `Path` is a file with the constants.

    With `loaded`, the inputs are on the devices already, and `load` takes no time: this is every run but the first, if they stay there.

    Nothing is measured, and how far off the times are is known only for one GPU and one CPU. An axis that is `UpTo` counts with the most that it
    can be. A plan that cannot be counted raises `ValueError`."""
    if not isinstance(plan, System):
        raise TypeError(f"estimate needs a plan, which compile(placement) makes, not {plan!r}")
    known = hardware if isinstance(hardware, Hardware) else Hardware.of(hardware)
    timed, lanes = _native.estimate(plan.text, known._constants(), loaded)
    instructions = tuple(Timed(at, kind, seconds, why, tuple(rounds)) for at, rounds, kind, seconds, why in timed)
    if not lanes:
        return Estimate(instructions, None)
    seconds, overlapped, hidden, exposed, one_by_one, together = lanes

    def runs(spans: _native.Spans) -> tuple[Span, ...]:
        return tuple(Span(instructions[n].at, tuple(devices), start, end, instructions[n].rounds) for n, devices, start, end in spans)

    open = tuple(Exposed(instructions[n].at, time, why, instructions[n].rounds) for n, time, why in exposed)
    return Estimate(instructions, _Lanes(seconds, overlapped, hidden, open, runs(one_by_one), runs(together)))
