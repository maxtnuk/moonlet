from moonlet.model import build
from moonlet.ops import dot, sum
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def scores[tok, hidden, out](x: {tok, hidden}, w: {out, hidden}, n: int) -> {out}:
    pooled = sum(x, over=tok) / n
    return dot(pooled, w, over=hidden)


model = build(scores, {"tok": 8, "hidden": 6, "out": 4}, n=8)
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "tok"}))
