"""What Python has in the place of the values and operations of a model, which it does not compute."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import FunctionType
from typing import Any, NoReturn

from . import _new_python  # noqa: F401


def not_run(name: str) -> NoReturn:
    raise TypeError(f"`{name}` is not computed by Python. Give the function that uses it to `moonlet.model.Model`")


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


@dataclass(frozen=True, eq=False)
class Operation:
    """What `op` makes of a function."""

    head: FunctionType
    rules: Mapping[str, object]
    """What `op` got: `{"whole": "over"}`."""

    def __call__(self, *args: object, **kwargs: object) -> Any:
        not_run(self.head.__name__)
