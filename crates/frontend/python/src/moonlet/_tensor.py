"""What an editor knows about a value of a model. It is for the heads of the operations here: a model writes shapes."""

from typing import NoReturn

from . import _new_python  # noqa: F401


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
