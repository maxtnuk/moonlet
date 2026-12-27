"""Two axes become one, and the wrong one of them is divided."""

from moonlet.model import Model
from moonlet.ops import flatten, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


def joined[tok, head, hd, hidden](x: {tok, head, hd}) -> {tok, hidden}:
    return silu(flatten(x, (head, hd), to=hidden))


model = Model(joined, {"tok": 8, "head": 2, "hd": 4})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    Placement(model, chips, {"chip": "hd"}).compile()
