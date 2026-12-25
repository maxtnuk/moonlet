from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def heads[tok, hidden, head, hd](x: {tok, hidden}, w: {hidden, head, hd}) -> {tok, head, hd}:
    return dot(x, w, over=hidden)


model = build(heads, {"tok": 16, "hidden": 8, "head": 2, "hd": 4})
chips = Topology("chip").group("node", 3, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "head"}))
print(*plan.warnings, sep="\n")
