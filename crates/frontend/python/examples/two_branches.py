"""Two branches that are added, divided over two chips."""

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


def both[tok, hidden, ffn](
    x: {tok, hidden},
    a_up: {hidden, ffn},
    a_down: {ffn, hidden},
    b_up: {hidden, ffn},
    b_down: {ffn, hidden},
) -> {tok, hidden}:
    a = dot(silu(dot(x, a_up, over=hidden)), a_down, over=ffn)
    b = dot(silu(dot(x, b_up, over=hidden)), b_down, over=ffn)
    return a + b


model = build(both, {"tok": 8, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "ffn"})

if __name__ == "__main__":
    placement.compile().save("both.system.moonlet")
