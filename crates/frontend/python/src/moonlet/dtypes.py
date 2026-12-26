"""Element types: how the cells of a tensor are stored.

    def scale[tok, hidden](x: {tok, hidden} @ bf16, w: {hidden} @ bf16) -> {tok, hidden} @ bf16:

`Mlp[hidden, ffn] @ bf16` is for all weights in the group that do not say their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["DType", "bf16", "f16", "f32", "f64", "i32", "i64"]


@dataclass(frozen=True)
class DType:
    """An element type, by its name in the logical program."""

    name: str

    def __call__(self, axis: Any) -> DType:
        """`nvfp4(hidden)`: cells along this axis share a scale."""
        return self

    def __rmatmul__(self, shape: Any) -> tuple[Any, DType]:
        # `build` reads the source. This is for tools that evaluate annotations
        return shape, self


f64 = DType("f64")
f32 = DType("f32")
f16 = DType("f16")
bf16 = DType("bf16")
i64 = DType("i64")
i32 = DType("i32")

# the names of PyTorch and NumPy
_OTHER = {"float64": "f64", "float32": "f32", "float16": "f16", "bfloat16": "bf16", "int64": "i64", "int32": "i32"}


def how_to_import(written: str) -> str:
    """The help for something that is no element type: `i32` that was not imported, or `torch.int32`."""
    last = written.rpartition(".")[2]
    name = _OTHER.get(last, last)
    known = isinstance(globals().get(name), DType)
    line = f"from moonlet.dtypes import {name if known else 'bf16'}"
    return f"write {name}: {line}" if known and name != written else line
