from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def attention[tok, head, hd, hidden](q: {tok, head, hd}, v: {tok, head, hd}, o: {head, hd, hidden}):
    y = q * v
    return dot(y, o, over=(head, hd))


model = build(attention, {"tok": 5, "head": 2, "hd": 4, "hidden": 8})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "head"}))
