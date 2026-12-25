"""What layer.py should compute, and how it is divided: python plan.py logs/wrong"""

import sys

from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def product[tok, h, c](a: {tok, h}, W: {h, c}) -> {tok, c}:
    return dot(a, W, over=h)


model = build(product, {"tok": 5, "h": 8, "c": 3})
chips = Topology("chip").group("row", 2, "nvlink").group("grid", 2, "network")
plan = compile(Placement(model, chips, {"row": "h"}))

if __name__ == "__main__":
    plan.show("group.html")
    answer = plan.follow(sys.argv[1], inputs="inputs")
    print(answer)
    sys.exit(not answer)
