"""A norm over a divided axis."""

from small_mlp import chips

from moonlet.model import build
from moonlet.ops import rmsnorm
from moonlet.placement import Placement


def f[tok, h](x: {tok, h}) -> {tok, h}:
    return rmsnorm(x, over=h)


if __name__ == "__main__":
    model = build(f, {"tok": 8, "h": 4})
    placement = Placement(model, chips, {"chip": "h"})
    placement.compile().show("norm.html")
