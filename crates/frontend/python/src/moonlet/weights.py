"""Groups of weights, in the head of a model function."""

from collections.abc import Iterator
from typing import Any

from . import _new_python  # noqa: F401
from ._tensor import not_run

__all__ = ["Params", "Stack"]


class Params:
    """A group of weights. Its type parameters are axes, and every line says the shape of one weight or group.

        class Mlp[hidden, ffn](Params):
            up: {hidden, ffn}
            down: {ffn, hidden}

    A line `moe: Moe[hidden, ffn] | None` is a weight that only exists if the model reads it.
    """

    def __init__(self) -> None:
        not_run(f"the weights `{type(self).__name__}`")


class Stack[axis, group](Params):
    """One group of weights for each entry of an axis: `layers: Stack[layer, Block[hidden, ffn]]`."""

    def __iter__(self) -> Iterator[group]:
        not_run("a loop over layers")

    def __len__(self) -> int:  # noqa: PLE0303
        not_run("the number of layers")

    def __getitem__(self, index: Any) -> group:
        not_run("a layer")
