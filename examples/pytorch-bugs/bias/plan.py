"""What layer.py should compute, and how it is divided: python plan.py logs/wrong"""

import sys

from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def layer[tok, h, c](x: {tok, h}, W: {h, c}, b: {c}) -> {tok, c}:
    return dot(x, W, over=h) + b


model = build(layer, {"tok": 5, "h": 8, "c": 3})
chips = Topology("chip").group("node", 2, "nvlink")
plan = compile(Placement(model, chips, {"chip": "h"}))

if __name__ == "__main__":
    plan.show("bias.html")
    answer = plan.follow(sys.argv[1], inputs="inputs")
    print(answer)
    sys.exit(not answer)
