"""A model with a step that needs all of the divided axis."""

from small_mlp import chips

from moonlet.model import build
from moonlet.ops import softmax
from moonlet.placement import Placement, compile


def scores[tok, hidden](x: {tok, hidden}) -> {tok, hidden}:
    return x + softmax(x, over=hidden)


model = build(scores, {"tok": 8, "hidden": 6})

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": "hidden"}))
    print(*plan.gathers)
    plan.show("scores.html")
