"""A model with two layers on eight chips: two in a node, two nodes in a rack, two racks."""

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Params, Stack


class Mlp[hidden, ffn](Params):
    up: {hidden, ffn}
    down: {ffn, hidden}


class Net[layer, hidden, ffn](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def mlp[batch, tok, hidden, ffn](x: {batch, tok, hidden}, p: Mlp[hidden, ffn]):
    wide = silu(dot(x, p.up, over=hidden))
    return x + dot(wide, p.down, over=ffn)


def net[batch, tok, layer, hidden, ffn](x: {batch, tok, hidden}, p: Net[layer, hidden, ffn]):
    for q in p.layers:
        x = mlp(x, q)
    return x


model = build(net, {"batch": 4, "tok": 8, "layer": 2, "hidden": 4, "ffn": 16})
chips = (
    Topology("chip")
    .group("node", 2, "nvswitch", bw=900)  # two chips make a node
    .group("rack", 2, "ib", bw=50)  # two nodes make a rack
    .group("cluster", 2, "ethernet", bw=12.5)  # two racks
)
placement = Placement(model, chips, {"rack": "layer", "node": "batch", "chip": "ffn"})

if __name__ == "__main__":
    compile(placement).show("eight-chips.html")
