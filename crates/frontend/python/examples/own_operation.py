"""A model with two operations that moonlet does not have."""

from moonlet.dtypes import i32
from moonlet.model import build
from moonlet.ops import op, take


@op
def floor[*rest](x: {*rest}) -> {*rest}: ...


@op(whole="over", at_most={"k": "over"})
def largest[*rest, over, k](x: {*rest, over}) -> ({*rest, k}, {*rest, k} @ i32): ...


def strongest[tok, expert, best](x: {tok, expert}, weight: {expert}) -> {tok, best}:
    v, i = largest(floor(x), over=expert, k=(best, 2))
    return v * take(weight, i, over=expert)


if __name__ == "__main__":
    print(build(strongest, {"tok": 8, "expert": 6}).text, end="")
