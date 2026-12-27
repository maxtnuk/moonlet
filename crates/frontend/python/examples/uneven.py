"""Five tokens over two chips."""

from moonlet.model import Model
from moonlet.placement import Placement
from moonlet.topology import Topology


def double[tok, h](x: {tok, h}) -> {tok, h}:
    return x * 2


model = Model(double, {"tok": 5, "h": 4})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    plan = Placement(model, chips, {"chip": "tok"}).compile()
    plan.show("uneven.html")
    print(plan.text, end="")
