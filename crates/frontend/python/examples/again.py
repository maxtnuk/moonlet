"""One value, divided along another axis in the middle of a model."""

from moonlet.model import build
from moonlet.ops import dot, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def both[tok, h, o](x: {tok, h}, w: {h, o}) -> {tok, o}:
    a = softmax(x, over=h)
    b = softmax(a, over=tok)
    return dot(b, w, over=h)


model = build(both, {"tok": 8, "h": 4, "o": 4})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": "tok", "a -> chip": "h"}))
    plan.show("again.html")
    print(plan.text, end="")
