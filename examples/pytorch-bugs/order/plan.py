"""What layer.py should compute, and how it is divided: python plan.py logs/wrong"""

import sys

from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def layer[tok, d, two, f](x: {tok, d}, w: {two, f, d}) -> {two, f, tok}:
    return dot(w, x, over=d)


model = build(layer, {"tok": 5, "d": 3, "two": 2, "f": 8})
chips = Topology("chip").group("node", 2, "nvlink")
plan = compile(Placement(model, chips, {"chip": "f", "w ->": "whole"}))

if __name__ == "__main__":
    plan.show("order.html")
    answer = plan.follow(sys.argv[1], inputs="inputs")
    print(answer)
    sys.exit(not answer)
