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
        # `Model` reads the source. This is for tools that evaluate annotations
        return shape, self


f64 = DType("f64")
f32 = DType("f32")
f16 = DType("f16")
bf16 = DType("bf16")
i64 = DType("i64")
i32 = DType("i32")
