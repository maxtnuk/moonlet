from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def scores[tok, hidden, out](x: {tok, hidden}, w: {out, hidden}) -> {out}:
    pooled = x.mean(0)
    return dot(pooled, w.transpose(0, 1), over=hidden)


model = build(scores, {"tok": 8, "hidden": 6, "out": 4})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "tok"}))
