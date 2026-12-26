from moonlet.model import build
from moonlet.ops import dot, erf
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def gelu(x: {...}) -> {...}: return x * (erf(x * 0.7071067811865476) + 1) * 0.5  # fmt: skip


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {ffn, hidden}, down: {hidden, ffn}) -> {tok, hidden}:
    return dot(gelu(dot(x, up, over=hidden)), down, over=ffn)


model = build(mlp, {"tok": 4, "hidden": 6, "ffn": 8})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "ffn"}))
