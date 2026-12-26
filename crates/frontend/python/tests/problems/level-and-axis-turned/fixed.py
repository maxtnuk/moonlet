from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
machines = Topology("chip").group("node", 2, "nvswitch").group("rack", 2, "ib")
plan = compile(Placement(model, machines, {"node": "tok", "chip": "ffn"}))
