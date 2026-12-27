from moonlet.model import Model
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
machines = Topology("chip").group("node", 2, "nvswitch").group("rack", 2, "ib")
plan = Placement(model, machines, {"rack": "tok", "chip": "ffn"}).compile()
