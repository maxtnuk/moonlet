"""The operations of a model. They are read by `moonlet.model.build`; calling one in Python is an error.

An axis is a type parameter of the function that uses it: in `def f[tok, hidden](...)`, write `over=hidden`.
"""

from collections.abc import Callable
from typing import Any, overload

from .dtypes import DType
from .weights import Stack, Tensor, not_run

__all__ = ["convert", "dot", "flatten", "put", "rename", "rmsnorm", "rotate_half", "silu", "softmax", "sort", "take", "top_k", "unflatten"]


def dot(a: Tensor, b: Tensor, *, over: Any) -> Tensor:
    """Multiplies and sums over an axis, or over several: `over=(kv, hd)`. This is the matrix product."""
    not_run("dot")


def silu(x: Tensor) -> Tensor:
    """`x * sigmoid(x)` for each cell."""
    not_run("silu")


def softmax(x: Tensor, *, over: Any) -> Tensor:
    """Positive numbers that add up to 1 along the axis `over`."""
    not_run("softmax")


def rmsnorm(x: Tensor, *, over: Any, eps: float = 1e-5) -> Tensor:
    """Divides by the root of the mean square along the axis `over`. `moonlet.layers.norm` also has the weight.

    `eps` is added to the mean, so that zeros are not divided by 0. It is a setting: known when the text is written.
    """
    not_run("rmsnorm")


def rotate_half(x: Tensor, *, axis: Any) -> Tensor:
    """The two halves of `axis` swapped, the new first one with its sign changed."""
    not_run("rotate_half")


def sort(x: Tensor, *, over: Any) -> Tensor:
    """In order along the axis `over`."""
    not_run("sort")


def top_k(x: Tensor, *, over: Any, k: int, to: Any) -> tuple[Tensor, Tensor]:
    """The `k` largest along `over`, and where they were. The axis `to` with `k` entries takes the place of `over`."""
    not_run("top_k")


def convert(x: Tensor, *, to: DType) -> Tensor:
    """The same values, stored with another element type: `convert(x, to=bf16)`. Nothing is converted by itself."""
    not_run("convert")


def rename(x: Tensor, axis: Any, *, to: Any, until: Any = None, same: Any = None) -> Tensor:
    """The same values, with another name for an axis.

    With `rename(k, tok, to=t, until=tok)`, each `tok` sees only the `t` up to itself. `until=slot[tok]` has the limit
    in a tensor. `same=doc`: only entries of the same `doc`.
    """
    not_run("rename")


def unflatten(x: Tensor, axis: Any, *, to: Any, sizes: Any) -> Tensor:
    """One axis becomes several: `unflatten(x, hidden, to=(head, hd), sizes=(4, ...))`. The first one counts most.

    So entry i of `hidden` is entry i // 2 of `head` and i % 2 of `hd`, if `hd` has 2 entries. `sizes` is a
    setting, in which `...` can stand once, for the size that follows from the others.
    """
    not_run("unflatten")


def flatten(x: Tensor, axes: Any, *, to: Any) -> Tensor:
    """Several axes become one: `flatten(h, (head, hd), to=hidden)`, the other way round of `unflatten`."""
    not_run("flatten")


@overload
def take[group](x: Stack[Any, group], index: Any, *, over: Any) -> group: ...
@overload
def take(x: Tensor, index: Any, *, over: Any) -> Tensor: ...
def take(x: Any, index: Any, *, over: Any) -> Any:
    """The entry `index` of the axis `over`: a number known now, or a tensor of numbers. Also of a `Stack`."""
    not_run("take")


def put(x: Tensor, index: Tensor, value: Tensor, *, over: Any) -> Tensor:
    """`x` with the entries `index` of the axis `over` replaced by `value`. `x` itself does not change."""
    not_run("put")


ALL: dict[Callable[..., Any], str] = {
    f: f.__name__ for f in (dot, silu, softmax, rmsnorm, rotate_half, sort, top_k, convert, rename, unflatten, flatten, take, put)
}
"""Every operation, by function."""
