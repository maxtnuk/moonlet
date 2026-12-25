from moonlet.model import build
from moonlet.ops import dot, sqrt
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def norm[tok, last](x: {tok, last}) -> {tok, last}:
    return x / sqrt(dot(x, x, over=last) + 1.0)


def project[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}) -> {tok, ffn}:
    return dot(norm(x), up, over=hidden)


model = build(project, {"tok": 8, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "ffn"}))
