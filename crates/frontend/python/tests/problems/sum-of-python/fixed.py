from moonlet.model import build
from moonlet.ops import dot, sum
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def pooled[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}) -> {out}:
    return dot(sum(x, over=tok), w, over=hidden)


model = build(pooled, {"tok": 8, "hidden": 4, "out": 3})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "tok"}))
