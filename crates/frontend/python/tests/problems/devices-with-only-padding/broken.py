from moonlet.model import Model
from moonlet.ops import dot
from moonlet.placement import Placement
from moonlet.topology import Topology


def heads[tok, hidden, head, hd](x: {tok, hidden}, w: {hidden, head, hd}) -> {tok, head, hd}:
    return dot(x, w, over=hidden)


model = Model(heads, {"tok": 16, "hidden": 8, "head": 2, "hd": 4})
chips = Topology("chip").group("node", 3, "nvswitch")
plan = Placement(model, chips, {"chip": "head"}).compile()
print(*plan.warnings, sep="\n")
