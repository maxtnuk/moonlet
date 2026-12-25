"""What layer.py should compute, and how it is divided: python plan.py logs/wrong"""

import sys

from moonlet.model import build
from moonlet.ops import sum
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def mean[tok, vocab](log_probs: {tok, vocab}, vocab_size: int) -> {tok}:
    return sum(log_probs, over=vocab) / vocab_size


model = build(mean, {"tok": 4, "vocab": 6}, vocab_size=6)
chips = Topology("chip").group("node", 2, "nvlink")
plan = compile(Placement(model, chips, {"chip": "vocab"}))

if __name__ == "__main__":
    plan.show("mean.html")
    answer = plan.follow(sys.argv[1], inputs="inputs")
    print(answer)
    sys.exit(not answer)
