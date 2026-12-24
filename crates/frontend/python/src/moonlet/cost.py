"""How long a plan would take, by an estimate. Nothing is run."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from . import _native
from ._text import System

__all__ = ["Estimate", "Hardware", "Timed", "estimate"]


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

    def _constants(self) -> _native.Constants:
        return self.muls_per_s, self.memory_bytes_per_s, dict(self.latency), dict(self.bytes_per_s)


@dataclass(frozen=True)
class Timed:
    """One instruction."""

    at: str
    """Where it is in the plan: `chip:m1`."""
    kind: str
    """Its name: `matmul`."""
    seconds: float | None
    why: str | None = None
    """Why it has no time."""


@dataclass(frozen=True)
class Estimate:
    """The estimated times of all instructions of a plan."""

    instructions: tuple[Timed, ...] = field(repr=False)

    @property
    def seconds(self) -> float:
        """The sum. If an instruction has no time, this raises `ValueError`: without it the plan would look too fast."""
        if self.unknown:
            why = dict.fromkeys(f"{t.kind}: {t.why}" for t in self.unknown)
            raise ValueError(
                f"{len(self.unknown)} of {len(self.instructions)} instructions have no time, so there is no sum. {'. '.join(why)}"
            )
        return self.known

    @property
    def known(self) -> float:
        """The sum of those that have a time."""
        return sum((t.seconds for t in self.instructions if t.seconds is not None), 0.0)

    @property
    def unknown(self) -> tuple[Timed, ...]:
        """Those that have none."""
        return tuple(t for t in self.instructions if t.seconds is None)

    def __str__(self) -> str:
        return f"{self.known:.3e} s" + (f" (+ {len(self.unknown)} without a time)" if self.unknown else "")


def estimate(plan: System, hardware: Hardware | os.PathLike[str]) -> Estimate:
    """Estimates how long each instruction of a plan takes, with the model `basic` of `moonlet-cost`. A `Path` is a file with the constants.

    The sum is not the running time: it does not know what overlaps. How far off it is was measured only on one CPU. An axis
    that is `UpTo` counts with the most that it can be. A plan that cannot be counted raises `ValueError`."""
    if not isinstance(plan, System):
        raise TypeError(f"estimate needs a plan, which compile(placement) makes, not {plan!r}")
    known = hardware if isinstance(hardware, Hardware) else Hardware.of(hardware)
    return Estimate(tuple(Timed(*one) for one in _native.estimate(plan.text, known._constants())))
