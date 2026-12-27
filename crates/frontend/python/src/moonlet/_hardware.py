"""How fast devices are. `moonlet.cost` shows this to users."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from . import _native
from ._at_call import at_the_call
from ._measure import Speeds
from ._save import save
from .dtypes import DType

__all__ = ["Hardware", "given", "origin"]


@dataclass(frozen=True)
class Hardware:
    """How fast the devices and links are, except for the bandwidths, which the topology has. Measure these numbers on your hardware."""

    muls_per_s: float
    """Multiplications per second of one device."""
    memory_bytes_per_s: float
    """Bytes per second that one device reads and writes in its own memory. If it has several, this is the default one."""
    latency: Mapping[str, float] = field(default_factory=dict, hash=False)
    """Seconds for each kind of link, as the topology calls it: `{"nvswitch": 1e-6}`."""
    bytes_per_s: Mapping[str, float] = field(default_factory=dict, hash=False)
    """For an instruction with a speed of its own, the bytes per second that it reads and writes: `{"softmax": 5e11}`. `load` has no time
    without it, and `softmax`, `silu` and others that are more than multiplications have one that is too short."""
    start: float = 0
    """Seconds that every compute instruction takes besides, however small it is. Links have `latency` instead, and `load` has nothing."""
    step: Mapping[str, float] = field(default_factory=dict, hash=False)
    """Seconds for each cell along the axis of an instruction, if that is not the last axis of its input: `{"softmax": 4e-7}`. On a GPU,
    PyTorch takes such a `softmax` line by line, so 4096 x 4096 cells take 20 times as long as along the last axis."""
    memories: Mapping[str, float] = field(default_factory=dict, hash=False)
    """The same as `memory_bytes_per_s` for each other memory of the topology that a plan uses: `{"sram": 2e13}`. A file has this as
    `memory_bytes_per_s.sram`."""
    _measured: Speeds | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        # copies, so that nobody changes them afterwards
        object.__setattr__(self, "latency", dict(self.latency))
        object.__setattr__(self, "bytes_per_s", dict(self.bytes_per_s))
        object.__setattr__(self, "step", dict(self.step))
        object.__setattr__(self, "memories", dict(self.memories))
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
        return Hardware(s.muls_per_s, s.memory_bytes_per_s, {}, s.bytes_per_s, s.start, s.step, _measured=s)

    @property
    def about(self) -> str:
        """Which GPU `measure` found the numbers on, how and when. Empty if one of them is another one now, and for all other numbers."""
        s = self._measured
        if not s or (s.muls_per_s, s.memory_bytes_per_s, s.start) != (self.muls_per_s, self.memory_bytes_per_s, self.start):
            return ""
        same = s.bytes_per_s.items() <= self.bytes_per_s.items() and s.step.items() <= self.step.items()
        return s.about if same else ""

    @at_the_call
    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Writes a file for `Hardware.of` and `moonlet-cost --constants`, with `about` as a comment. A file with something else
        stays as it is, and this raises `FileExistsError`. `overwrite=True` replaces it."""
        names = {"muls_per_s": self.muls_per_s, "memory_bytes_per_s": self.memory_bytes_per_s, "start": self.start}
        names |= {f"memory_bytes_per_s.{k}": x for k, x in self.memories.items()}
        names |= {f"bytes_per_s.{k}": x for k, x in self.bytes_per_s.items()} | {f"latency.{k}": x for k, x in self.latency.items()}
        names |= {f"step.{k}": x for k, x in self.step.items()}
        width = max(map(len, names))
        text = "".join(f"# {line}\n" for line in self.about.splitlines()) + "".join(f"{k:{width}} {_short(x)}\n" for k, x in names.items())
        # a link can have a name here that a file cannot have, such as one with a space
        if _native.constants(text) != self._constants():
            raise ValueError("a file cannot have these names")
        save(text, path, overwrite, "hardware", "Hardware.of({})")

    def _constants(self) -> _native.Constants:
        latency, bytes_per_s, step, memories = map(dict, (self.latency, self.bytes_per_s, self.step, self.memories))
        return self.muls_per_s, self.memory_bytes_per_s, latency, bytes_per_s, self.start, step, memories


def _short(x: float) -> str:
    """`5910000000000.0` → `5.91e+12`: as few digits as give the same number."""
    return next(t for digits in range(17) if float(t := f"{x:.{digits}e}") == x)


def given(hardware: Hardware | os.PathLike[str]) -> Hardware:
    """A `Path` is a file with the constants."""
    return hardware if isinstance(hardware, Hardware) else Hardware.of(hardware)


def origin(hardware: Hardware | os.PathLike[str]) -> str:
    """What comes after "the speeds" on a page. Only numbers that were measured are said to be."""
    if not isinstance(hardware, Hardware):
        return f"in {os.fspath(hardware)}"
    if not hardware.about:
        return "given in Python"
    others = [name for name, given in (("the links", hardware.latency), ("the other memories", hardware.memories)) if given]
    return f"of {hardware.about.splitlines()[0]}{f', except for those of {" and ".join(others)}' if others else ''}"
