"""Compares a run of layer.py with its plan, in which `decayed` is one instruction: python check_layer.py logs/right"""

import sys

from moonlet.model import build
from moonlet.ops import Axis, dot, op
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.view import show
from moonlet.weights import Tensor


@op("x{*, tok}, rate{*} -> {*, tok}")
def decayed_sum(x: Tensor, rate: Tensor, *, tok: Axis): ...


def layer[tok, hidden, h](x: {tok, hidden}, up: {h, hidden}, rate: {h}, down: {hidden, h}) -> {tok, hidden}:
    y = decayed_sum(dot(x, up, over=hidden), rate, tok=tok)
    return dot(y, down, over=h)


model = build(layer, {"tok": 8, "hidden": 4, "h": 6})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "h"})

if __name__ == "__main__":
    logs = sys.argv[1]
    answer = compile(placement).follow(logs)
    print(answer)
    show(logs, "decayed.html")
    sys.exit(not answer)
