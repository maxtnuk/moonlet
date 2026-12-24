"""Five tokens over two chips."""

from moonlet.model import build
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def double[tok, h](x: {tok, h}) -> {tok, h}:
    return x * 2


model = build(double, {"tok": 5, "h": 4})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": "tok"}))
    plan.show("uneven.html")
    print(plan.text, end="")
