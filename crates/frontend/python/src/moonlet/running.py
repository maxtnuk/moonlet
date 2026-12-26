"""Devices that stay: a program that is started once, and run for every token."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from array import array as numbers
from collections.abc import Buffer, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from . import _native

__all__ = ["Running", "Value"]

type Value = Buffer | float | Sequence[Value]
"""An array of NumPy, or anything else that a `memoryview` can be made of, or numbers in lists."""

# Loads only the part in Rust, and exactly the one of this process, wherever that is.
_DEVICE = """\
import sys
from importlib.machinery import ExtensionFileLoader, ModuleSpec
loader = ExtensionFileLoader("_native", sys.argv[1])
native = loader.create_module(ModuleSpec("_native", loader, origin=sys.argv[1]))
loader.exec_module(native)
sys.exit(native.device(sys.argv[2:]))
"""


class Running:
    """The devices of a plan, each a process of its own on this computer. Made by `Plan.start`.

    Use it in a `with` statement, or call `close`. The devices end with this process at the latest."""

    def __init__(
        self,
        system: str,
        first: Mapping[str, Value],
        carry: Mapping[str, str] | None,
        limit: float,
        device_programs: Mapping[str, str | os.PathLike[str]] | None = None,
        names: Sequence[tuple[str, str]] = (),
    ) -> None:
        if not sys.executable:
            raise RuntimeError("the devices are started as Python programs, but sys.executable does not say where Python is")
        given = [(name, array(name, x)) for name, x in first.items()]
        with tempfile.TemporaryDirectory(prefix="moonlet-") as folder:
            before = ["-I", "-c", _DEVICE, _native.__file__]
            pairs = None if carry is None else list(carry.items())
            self._all = _native.Running(
                system, str(Path(folder) / "parts"), sys.executable, before, dict(device_programs or {}), given, pairs, limit, list(names)
            )

    @property
    def inputs(self) -> tuple[str, ...]:
        """The names of all inputs, also of those that stay on the devices."""
        return tuple(self._all.inputs)

    @property
    def returns(self) -> tuple[str, ...]:
        """The names of what `run` returns, in this order: all results but those that stay on the devices."""
        return tuple(self._all.returns)

    @property
    def processes(self) -> tuple[int, ...]:
        """The numbers of the processes, in the order of the devices."""
        return tuple(self._all.processes)

    def run(self, inputs: Mapping[str, Value] | None = None, /, **more: Value) -> Any:
        """Runs the program once, with all inputs that do not stay on the devices. Returns its result as a `memoryview`, or a tuple of
        them if there is not exactly one. `numpy.asarray(y)` makes an array of it without a copy.

        A wrong input raises `ValueError` or `TypeError`; nothing has run then, and the next call can be right. If a device fails,
        this raises `RuntimeError`: all devices have ended, and what they kept is lost. So it is after Ctrl-C."""
        results = tuple(_array(*x) for x in self._all.run([(name, array(name, x)) for name, x in joined(inputs, more).items()]))
        return results[0] if len(results) == 1 else results

    def read(self, input: str) -> memoryview:
        """The whole value of an input that stays on the devices, as the next run will read it."""
        return _array(*self._all.read(input))

    def close(self) -> None:
        """Ends the devices."""
        self._all.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def joined(inputs: Mapping[str, Value] | None, more: Mapping[str, Value]) -> dict[str, Value]:
    """All inputs in one dictionary. Names such as `p.gate` cannot stand before a `=`, so there are two ways to give an input."""
    all = dict(inputs or {})
    if twice := all.keys() & more.keys():
        raise TypeError(f"given twice: {', '.join(sorted(twice))}")
    return all | dict(more)


def _array(format: Any, shape: list[int], cells: bytearray) -> memoryview:
    return memoryview(cells).cast(format, shape)


def array(name: str, x: Value) -> _native.Array:
    if sys.byteorder != "little":
        raise NotImplementedError("values are given to devices only on computers with little-endian numbers")
    if isinstance(x, int | float | list | tuple):
        shape, cells = _numbers(name, x)
        return "d", shape, numbers("d", cells).tobytes()
    try:
        view = memoryview(x)  # ty: ignore[invalid-argument-type]
    except TypeError:
        help = ". For a tensor of PyTorch, write x.numpy()" if type(x).__module__ == "torch" else ""
        raise TypeError(f"{name} is a {type(x).__name__}, and not an array or numbers in lists{help}") from None
    kind = view.format.removeprefix("<").removeprefix("@")
    if kind in ("i", "l", "q"):
        kind = {4: "i", 8: "q"}[view.itemsize]
    elif kind not in ("e", "f", "d"):
        raise TypeError(
            f"{name} has cells of the format {view.format!r}. Give it as f16, f32, f64, i32 or i64, for example with x.astype('float32')"
        )
    return kind, list(view.shape or ()), view.tobytes()


def _numbers(name: str, x: object) -> tuple[list[int], list[float]]:
    if not isinstance(x, list | tuple):
        n = float(x)  # ty: ignore[invalid-argument-type]
        if n != x and not math.isnan(n):
            raise ValueError(f"{name}: {x} is too large to be given in a list. Up to 2**53 is possible")
        return [], [n]
    parts = [_numbers(name, y) for y in x]
    shapes = [shape for shape, _ in parts]
    if any(s != shapes[0] for s in shapes):
        raise ValueError(f"{name}: lists that stand side by side must have the same length")
    return [len(x), *(shapes[0] if shapes else [])], [n for _, cells in parts for n in cells]
