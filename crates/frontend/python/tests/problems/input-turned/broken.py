from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "ffn"}))

x = [[1.0] * 4] * 8
up = [[0.5] * 16] * 4
down = [[0.25] * 16] * 4
with plan.start(up=up, down=down) as devices:
    y = devices.run(x=x)
