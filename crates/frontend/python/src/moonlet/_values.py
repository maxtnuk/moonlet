"""What users give to devices: arrays, or numbers in lists."""

from __future__ import annotations

import math
import sys
from array import array as numbers
from collections.abc import Buffer, Mapping, Sequence

from . import _native
from .errors import codes

type Value = Buffer | float | Sequence[Value]
"""An array of NumPy, or anything else that a `memoryview` can be made of, or numbers in lists."""


def joined(inputs: Mapping[str, Value] | None, more: Mapping[str, Value]) -> dict[str, Value]:
    """All inputs in one dictionary. Names such as `p.gate` cannot stand before a `=`, so there are two ways to give an input."""
    all = dict(inputs or {})
    if twice := all.keys() & more.keys():
        raise TypeError(f"given twice: {codes(sorted(twice))}")
    return all | dict(more)


def array(name: str, x: Value) -> _native.Array:
    if sys.byteorder != "little":
        raise NotImplementedError("values are given to devices only on computers with little-endian numbers")
    if isinstance(x, int | float | list | tuple):
        shape, cells = _numbers(name, x)
        return "d", shape, numbers("d", cells).tobytes()
    try:
        view = memoryview(x)  # ty: ignore[invalid-argument-type]
    except TypeError:
        help = ". For a tensor of PyTorch, write `x.numpy()`" if type(x).__module__ == "torch" else ""
        raise TypeError(f"`{name}` is a `{type(x).__name__}`, and not an array or numbers in lists{help}") from None
    kind = view.format.removeprefix("<").removeprefix("@")
    if kind in ("i", "l", "q"):
        kind = {4: "i", 8: "q"}[view.itemsize]
    elif kind not in ("e", "f", "d"):
        raise TypeError(
            f"`{name}` has cells of the format `{view.format!r}`. Give it as `f16`, `f32`, `f64`, `i32` or `i64`, for example with `x.astype('float32')`"
        )
    return kind, list(view.shape or ()), view.tobytes()


def _numbers(name: str, x: object) -> tuple[list[int], list[float]]:
    if not isinstance(x, list | tuple):
        n = float(x)  # ty: ignore[invalid-argument-type]
        if n != x and not math.isnan(n):
            raise ValueError(f"`{name}`: {x} is too large to be given in a list. Up to `2**53` is possible")
        return [], [n]
    parts = [_numbers(name, y) for y in x]
    shapes = [shape for shape, _ in parts]
    if any(s != shapes[0] for s in shapes):
        raise ValueError(f"`{name}`: lists that stand side by side must have the same length")
    return [len(x), *(shapes[0] if shapes else [])], [n for _, cells in parts for n in cells]
