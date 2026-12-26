from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Params


class Mlp[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    return dot(silu(dot(x, p.up, over=hidden)), p.down, over=ffn)


model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "ffn"}))

up = [[0.5] * 16] * 4
down = [[0.25] * 4] * 16
with plan.start(p_up=up, p_down=down) as devices:
    y = devices.run(x=[[1.0] * 4] * 8)
