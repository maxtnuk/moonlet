"""The MLP of a Llama layer on two chips."""

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})
chips = Topology("chip", node=Level(2, "nvswitch"))
placement = Placement(model, chips, {"chip": "ffn"})

if __name__ == "__main__":
    plan = compile(placement)
    plan.save("plan.system.moonlet")
    plan.show("plan.html")
