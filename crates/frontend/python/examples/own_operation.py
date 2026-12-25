"""A model with two operations that moonlet does not have."""

from moonlet.model import build
from moonlet.ops import Axis, NewAxis, op, take
from moonlet.weights import Tensor


@op("x{*} -> {*}")
def floor(x: Tensor): ...


@op("x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over")
def largest(x: Tensor, *, over: Axis, k: NewAxis): ...


def strongest[tok, expert, best](x: {tok, expert}, weight: {expert}) -> {tok, best}:
    v, i = largest(floor(x), over=expert, k=(best, 2))
    return v * take(weight, i, over=expert)


if __name__ == "__main__":
    print(build(strongest, {"tok": 8, "expert": 6}).text, end="")
