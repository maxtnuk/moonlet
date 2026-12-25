"""The types in the head of a model function: groups of weights, and tensors."""

from collections.abc import Iterator
from typing import Any, NoReturn

from . import _new_python  # noqa: F401

__all__ = ["Params", "Stack", "Tensor"]


def not_run(name: str) -> NoReturn:
    raise TypeError(f"{name} is not computed by Python. Give the function that uses it to moonlet.build")


class Tensor:
    """What an editor can know about a tensor. No object of this class is ever made."""

    def __init__(self) -> None:
        not_run("a tensor")

    def __add__(self, other: Tensor | float) -> Tensor:
        not_run("+")

    __radd__ = __add__

    def __sub__(self, other: Tensor | float) -> Tensor:
        not_run("-")

    __rsub__ = __sub__

    def __mul__(self, other: Tensor | float) -> Tensor:
        not_run("*")

    __rmul__ = __mul__

    def __truediv__(self, other: Tensor | float) -> Tensor:
        not_run("/")

    def __neg__(self) -> Tensor:
        not_run("-")


class Params:
    """A group of weights. Its type parameters are axes, and every line says the shape of one weight or group.

        class Mlp[hidden, ffn](Params):
            up: {hidden, ffn}
            down: {ffn, hidden}

    A line `moe: Moe[hidden, ffn] | None` is a weight that only exists if the model reads it.
    """

    def __init__(self) -> None:
        not_run(f"the weights {type(self).__name__}")


class Stack[axis, group](Params):
    """One group of weights for each entry of an axis: `layers: Stack[layer, Block[hidden, ffn]]`."""

    def __iter__(self) -> Iterator[group]:
        not_run("a loop over layers")

    def __len__(self) -> int:  # noqa: PLE0303
        not_run("the number of layers")

    def __getitem__(self, index: Any) -> group:
        not_run("a layer")
