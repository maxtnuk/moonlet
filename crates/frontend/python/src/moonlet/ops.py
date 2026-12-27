"""The operations of a model. They are read by `moonlet.model.build`; calling one in Python is an error.

An axis is a type parameter of the function that uses it: in `def f[tok, hidden](...)`, write `over=hidden`.
`op` defines another operation.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import FunctionType
from typing import Any, overload

from . import _new_python  # noqa: F401
from ._tensor import Tensor, not_run
from .dtypes import DType
from .errors import no_operation, operation
from .weights import Stack

__all__ = [
    "amax",
    "convert",
    "cos",
    "cut",
    "dot",
    "erf",
    "exp",
    "flatten",
    "join",
    "log",
    "maximum",
    "minimum",
    "op",
    "outer",
    "position",
    "put",
    "rename",
    "rmsnorm",
    "rotate_half",
    "silu",
    "sin",
    "softmax",
    "sort",
    "sqrt",
    "sum",
    "take",
    "topk",
    "unflatten",
    "window",
]

type Names = str | tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Operation:
    """What `op` makes of a function."""

    head: FunctionType
    rules: Mapping[str, object]
    """What `op` got: `{"whole": "over"}`."""

    def __call__(self, *args: object, **kwargs: object) -> Any:
        not_run(self.head.__name__)


# `...`: a call also names the axes, and the head has no argument for them
@overload
def op(head: Callable[..., object], /) -> Callable[..., Any]: ...
@overload
def op(
    *, whole: Names = ..., sum: Names = ..., at_most: Mapping[str, str] = ..., linear: str | tuple[tuple[str, ...], ...] = ...
) -> Callable[[Callable[..., object]], Callable[..., Any]]: ...
def op(head: Any = None, /, **rules: Any) -> Any:
    """Defines an operation that a device program computes. The head below it says the shapes, as that of a model function.

        @op(whole="over", at_most={"k": "over"})
        def bottom_k[*rest, over, k](x: {*rest, over}) -> ({*rest, k}, {*rest, k} @ i32): ...

    It is called as `v, i = bottom_k(x, over=expert, k=(low, 2))`: the values, then the axes by their names here. `*rest` stands for all
    other axes. `k` is only in the results, so the call makes it, with its size.

    `whole="over"`: no device may have only a piece of `over`. This also holds if nothing is said about an axis with a name.
    `sum="over"`: the operation adds up along `over`, so devices with pieces of it have parts of the sum.
    `at_most={"k": "over"}`: `k` takes the place of `over`, and is not longer.
    `linear="x"`: `x` can be a part of a sum, and the result is one then. `linear=(("a", "b"),)`: `a` and `b` together, as in a + b.
    """
    if isinstance(head, str):
        raise TypeError(f"`op` reads the shapes in the head of the function, and takes no text\n  help: {_BY_HEAD}")
    for word in rules:
        if word not in RULES:
            raise TypeError(f"`op` does not take `{word}`\n  help: it takes {', '.join(f'`{r}`' for r in RULES)}")

    def define(head: object) -> Operation:
        if not isinstance(head, FunctionType):
            raise TypeError(f"`op` defines an operation from a function, not from {head!r}")
        return Operation(head, rules)

    return define if head is None else define(head)


RULES = ("whole", "sum", "at_most", "linear")
_BY_HEAD = f"write {operation('f', axes=['over'])}"


def dot(a: Tensor, b: Tensor, *, over: Any) -> Tensor:
    """Multiplies and sums over an axis, or over several: `over=(kv, hd)`. `dot(x, w, over=hidden)` is a matrix product."""
    not_run("dot")


def outer(a: Tensor, b: Tensor) -> Tensor:
    """Multiplies each cell of `a` with each of `b`; along an axis that both have, only matching cells. The result has the axes of `a`, then the others of `b`."""
    not_run("outer")


def position(axis: Any) -> Tensor:
    """The number of each entry of an axis, from 0, as `i32`: `convert(position(tok), to=f32)`."""
    not_run("position")


def maximum(a: Tensor | float, b: Tensor | float) -> Tensor:
    """The larger one of two cells, or of each cell and a number. One of the two has all axes of the other."""
    not_run("maximum")


def minimum(a: Tensor | float, b: Tensor | float) -> Tensor:
    """The smaller one of two cells, or of each cell and a number. One of the two has all axes of the other."""
    not_run("minimum")


def silu(x: Tensor) -> Tensor:
    """`x * sigmoid(x)` for each cell."""
    not_run("silu")


def exp(x: Tensor) -> Tensor:
    """e to the power of each cell."""
    not_run("exp")


def log(x: Tensor) -> Tensor:
    """The natural logarithm of each cell. For that of a number, write `math.log`."""
    not_run("log")


def erf(x: Tensor) -> Tensor:
    """The error function of each cell, which the exact gelu needs: `x * (erf(x * 0.7071067811865476) + 1) * 0.5`. For that of a number,
    write `math.erf`."""
    not_run("erf")


def sqrt(x: Tensor) -> Tensor:
    """The square root of each cell. For the root of a number, write `math.sqrt`."""
    not_run("sqrt")


def cos(x: Tensor) -> Tensor:
    """The cosine of each cell, in radians."""
    not_run("cos")


def sin(x: Tensor) -> Tensor:
    """The sine of each cell, in radians."""
    not_run("sin")


def amax(x: Tensor, *, over: Any) -> Tensor:
    """The largest cell along the axis `over`. The result does not have this axis."""
    not_run("amax")


def sum(x: Tensor, *, over: Any) -> Tensor:
    """The cells along the axis `over` added up. The result does not have this axis."""
    not_run("sum")


def softmax(x: Tensor, *, over: Any) -> Tensor:
    """Positive numbers that add up to 1 along the axis `over`."""
    not_run("softmax")


def rmsnorm(x: Tensor, *, over: Any, eps: float = 1e-5) -> Tensor:
    """Divides by the root of the mean square along the axis `over`. `moonlet.layers.norm` also has the weight.

    `eps` is added to the mean, so that zeros are not divided by 0. It is a setting: known when the text is written.
    """
    not_run("rmsnorm")


def rotate_half(x: Tensor, *, axis: Any) -> Tensor:
    """The two halves of `axis` swapped, the new first one with its sign changed: `[1, 2, 3, 4]` → `[-3, -4, 1, 2]`."""
    not_run("rotate_half")


def sort(x: Tensor, *, over: Any) -> Tensor:
    """The cells along the axis `over`, the smallest first: `[2, 9, 5]` → `[2, 5, 9]`."""
    not_run("sort")


def topk(x: Tensor, *, over: Any, k: int, to: Any) -> tuple[Tensor, Tensor]:
    """The `k` largest along `over`, the largest first, and where they were: `[2, 9, 5]` → `[9, 5]` and `[1, 2]` for `k=2`.

    The axis `to` with `k` entries takes the place of `over`.
    """
    not_run("topk")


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


def cut(x: Tensor, axis: Any, *, to: Any, sizes: Any) -> tuple[Tensor, ...]:
    """Neighbouring parts of an axis, each a tensor: `a, b = cut(m, mix, to=(pre, rest), sizes=(4, ...))`.

    Together they are all of the axis. `sizes` is a setting, in which `...` can stand once, for what is left.
    """
    not_run("cut")


def join(values: Any, axes: Any, *, to: Any) -> Tensor:
    """One after the other along an axis: `join((near, far), (win, pick), to=at)`, with the axis of each. The others are the same."""
    not_run("join")


def window(
    x: Tensor, axis: Any, *, to: Any, size: int | None = None, stride: int = 1, dilation: int = 1, before: int = 0, after: int = 0
) -> Tensor:
    """For each entry of an axis its neighbours, as an axis of their own: `window(x, tok, to=(tok, k), size=4, before=3)`.

    Entry `a` of window `out` is entry `out * stride + a * dilation - before` of the axis. With `before` and `after`, windows begin
    and end outside of `x`, where there is nothing: such entries count 0 in a sum, and never in `amax` and `softmax`. The number of
    windows follows from these numbers. They are settings, and `size` can be left out if the second axis has a size, as that of a weight.

        sum(window(x, tok, to=(tok, k), before=3) * w, over=k)     # a causal convolution with w: {hidden, k}, and k is 4
        amax(window(x, row, to=(out, a), size=2, stride=2), over=a)  # max pooling
    """
    not_run("window")


@overload
def take[group](x: Stack[Any, group], index: Any, *, over: Any) -> group: ...
@overload
def take(x: Tensor, index: Any, *, over: Any) -> Tensor: ...
def take(x: Any, index: Any, *, over: Any) -> Any:
    """The entry `index` of the axis `over`: a number known now, or a tensor of numbers. Also of a `Stack`.

    `take(x, -1, over=tok)` is the last token, and `take(p.embed, ids, over=vocab)` has the row of each of `ids`.
    """
    not_run("take")


def put(x: Tensor, index: Tensor, value: Tensor, *, over: Any) -> Tensor:
    """`x` with the entries `index` of the axis `over` replaced by `value`: `cache = put(cache, slot, new, over=ctx)`.

    `x` itself does not change."""
    not_run("put")


def _no_name(name: str) -> str:
    if name in ("Axis", "NewAxis"):
        return f"moonlet.ops has no `{name}`: the axes of an operation stand in brackets\n  help: {_BY_HEAD}"
    return "\n  help: ".join((f"moonlet.ops has no {name}", *no_operation(name, __all__)))


ALL: dict[Callable[..., Any], str] = {
    f: f.__name__
    for f in (
        dot,
        outer,
        position,
        maximum,
        minimum,
        silu,
        exp,
        log,
        erf,
        sqrt,
        cos,
        sin,
        sum,
        amax,
        softmax,
        rmsnorm,
        rotate_half,
        sort,
        topk,
        convert,
        rename,
        unflatten,
        flatten,
        cut,
        join,
        take,
        put,
        window,
    )
}
"""Every operation, by function."""
