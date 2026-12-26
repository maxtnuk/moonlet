"""The speeds of a device and of a link, from the times of a few operations. What runs them is given, so this needs no PyTorch."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from statistics import median
from typing import Protocol

__all__ = ["Runs", "Speeds", "Talks", "link", "speeds"]

MIB = 1 << 20
OWN = ("softmax", "silu", "rmsnorm", "div", "reciprocal", "sqrt", "exp", "log", "erf", "cos", "sin")
"""The operations whose number of multiplications is not known (`Muls::Unknown` in Rust), so each has a speed of its own."""
STEPS = ("softmax",)
"""What PyTorch does line by line on a GPU if the axis is not the last one. A sum and a maximum along it take no longer."""
APART = 4096, 1024
SHORT = ("add", "mul", "copy", "join", "silu", "softmax", "matmul")
SLOW = 0.05
"""Seconds. A product that takes longer is measured with smaller matrices, as `f64` on a GPU for games."""


class Runs(Protocol):
    """A device that computes in one element type."""

    name: str
    program: str
    """What gives it the operations: `PyTorch 2.16.0`."""
    cell: int
    """Bytes of one cell."""

    def free(self) -> int:
        """Bytes of its memory that nobody uses."""
        ...

    def warm(self, n: int) -> None:
        """Computes for a while, because a device that had nothing to do is slow at first. `n` is as for `matmul`."""
        ...

    def seconds(self, kind: str, *shape: int) -> float:
        """The seconds of one operation: a `matmul` of two square matrices, or another one on values of this shape."""
        ...

    def across(self, kind: str, *shape: int) -> float:
        """As `seconds`, but along the first axis of two."""
        ...

    def short(self, kind: str, n: int) -> float:
        """Seconds of the operation on a few cells, when the next one already waits for the device: they are given to it while it still
        does a `matmul` with `n`."""
        ...


@dataclass(frozen=True)
class Speeds:
    muls_per_s: float
    memory_bytes_per_s: float
    bytes_per_s: dict[str, float]
    start: float
    step: dict[str, float]
    about: str


def speeds(device: Runs, dtype: str, day: str) -> Speeds:
    free = device.free()
    n, rows = _sizes(free, device.cell)
    if not rows:
        least = 6 * LEAST // MIB
        raise RuntimeError(
            f"{device.name} has {free // MIB} MiB of free memory, and measuring needs {least} MiB, so that the values are larger than its caches: "
            "close other programs that use it"
        )
    device.warm(n)
    while (product := device.seconds("matmul", n)) > SLOW and n > 512:
        n //= 2
    cells = rows * COLUMNS

    def speed(kind: str, values: int) -> float:
        return _rounded(values * cells * device.cell / device.seconds(kind, rows, COLUMNS))

    return Speeds(
        muls_per_s=_rounded(n**3 / product),
        # two are read, and one is written
        memory_bytes_per_s=speed("add", 3),
        bytes_per_s={kind: speed(kind, 3 if kind == "div" else 2) for kind in OWN},
        start=_rounded(median(device.short(kind, n) for kind in SHORT)),
        step={kind: _rounded(max(0.0, device.across(kind, *APART) - device.seconds(kind, *APART)) / APART[0]) for kind in STEPS},
        about=f"{device.name}, {dtype}, measured with {device.program} on {day}\n"
        f"matmul of {n} x {n} x {n}, the others of {rows} x {COLUMNS}, start from {', '.join(SHORT)} of a few cells, "
        f"step from {APART[0]} x {APART[1]}",
    )


COLUMNS = 8192
LEAST = 64 * MIB
"""Bytes of one value: more than the caches of most devices."""


def _sizes(free: int, cell: int) -> tuple[int, int]:
    """The rows of a matrix to multiply, and those of the other values, of which up to three are there. All take at most half of the free
    memory. No rows if there is too little."""
    for value in _halves(512 * MIB, LEAST):
        if 6 * value <= free:
            rows = value // (COLUMNS * cell)
            return 4096 if value >= 4096 * 4096 * cell else 2048, rows
    return 0, 0


def _halves(n: int, least: int) -> Iterator[int]:
    while n >= least:
        yield n
        n //= 2


def _rounded(x: float) -> float:
    """More digits would only be noise."""
    return float(f"{x:.2e}")


FEW, MANY = 256 << 10, 64 << 20
"""Bytes of the large communication. Of 16 MiB, two GPUs over PCIe still had 6 % less bandwidth than of 256 MiB."""
SMALLER = 64
"""How many times smaller the small communication is. Then `latency` is a good part of its time, on a fast link as on a slow one."""
LONG = 0.01
"""Seconds. A communication that would take longer is measured with fewer bytes, as over Ethernet."""


class Talks(Protocol):
    """Devices that communicate."""

    size: int
    """How many devices the link joins."""

    def seconds(self, kind: str, given: int) -> float:
        """The seconds of one `all_reduce` or `all_gather` to which each device gives so many bytes. All devices are told the same number."""
        ...


def link(devices: Talks) -> tuple[float, float]:
    """GB/s and seconds. Solves `latency + bytes ÷ bw`, as `Basic` in Rust counts, for a small and a large communication."""

    def seconds(crossing: int) -> float:
        k = devices.size
        # the bytes that cross a link are those of `Ring` in Rust: 2(k−1)/k of what a device gives, and k−1 times as many
        both = devices.seconds("all_reduce", crossing * k // (2 * (k - 1))), devices.seconds("all_gather", crossing // (k - 1))
        return sum(both) / 2

    large = FEW
    while (long := seconds(large)) * 4 < LONG and large < MANY:
        large *= 4
    small = large // SMALLER
    short = seconds(small)
    if short >= long:
        raise RuntimeError(f"{small} bytes took as long as {large}: close other programs that use the devices, and measure again")
    per_byte = (long - short) / (large - small)
    # noise can make it less than nothing if the bytes take nearly all of the time
    latency = max(0.0, short - small * per_byte)
    return float(f"{1e-9 / per_byte:.2e}"), float(f"{latency:.1e}")
