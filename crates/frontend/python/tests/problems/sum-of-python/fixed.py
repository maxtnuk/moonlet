from moonlet.model import Model
from moonlet.ops import dot, sum
from moonlet.placement import Placement
from moonlet.topology import Topology


def pooled[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}) -> {out}:
    return dot(sum(x, over=tok), w, over=hidden)


model = Model(pooled, {"tok": 8, "hidden": 4, "out": 3})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = Placement(model, chips, {"chip": "tok"}).compile()
