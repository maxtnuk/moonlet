"""Compares a run of layer.py with its plan, in which `decayed` is one instruction: python check_layer.py run/right"""

import sys

from moonlet.model import Model
from moonlet.ops import dot, op
from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.view import show


@op
def decayed_sum[*rest, tok](x: {*rest, tok}, rate: {*rest}) -> {*rest, tok}: ...


def layer[tok, hidden, h](x: {tok, hidden}, up: {h, hidden}, rate: {h}, down: {hidden, h}) -> {tok, hidden}:
    y = decayed_sum(dot(x, up, over=hidden), rate, tok=tok)
    return dot(y, down, over=h)


model = Model(layer, {"tok": 8, "hidden": 4, "h": 6})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "h"})

if __name__ == "__main__":
    run = sys.argv[1]
    answer = placement.compile().follow(run)
    print(answer)
    show(run, "decayed.html")
    sys.exit(not answer)
