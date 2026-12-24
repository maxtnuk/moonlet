"""Two layers on two nodes."""

from moonlet.model import build
from moonlet.ops import silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology
from moonlet.weights import Params, Stack


class Scale[h](Params):
    w: {h}


class Net[h, layer](Params):
    layers: Stack[layer, Scale[h]]


def step[tok, h](x: {tok, h}, p: Scale[h]) -> {tok, h}:
    return silu(x * p.w)


def net[tok, h, layer](x: {tok, h}, p: Net[h, layer]) -> {tok, h}:
    for q in p.layers:
        x = step(x, q)
    return x


model = build(net, {"tok": 8, "h": 4, "layer": 2})
chips = Topology("chip", node=Level(2, "nvswitch"), rack=Level(2, "ib"))

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"node": "layer"}))
    plan.show("pipeline.html")
    print(plan.text, end="")
