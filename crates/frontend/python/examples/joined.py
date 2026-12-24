"""Two axes become one, and the wrong one of them is divided."""

from moonlet.model import build
from moonlet.ops import flatten, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def joined[tok, head, hd, hidden](x: {tok, head, hd}) -> {tok, hidden}:
    return silu(flatten(x, (head, hd), to=hidden))


model = build(joined, {"tok": 8, "head": 2, "hd": 4})
chips = Topology("chip", node=Level(2, "nvswitch"))

if __name__ == "__main__":
    compile(Placement(model, chips, {"chip": "hd"}))
