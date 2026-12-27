"""One matrix product, whose sum is divided over two chips."""

from moonlet.model import Model
from moonlet.ops import dot
from moonlet.placement import Placement
from moonlet.topology import Topology


def product[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}) -> {tok, out}:
    return dot(x, w, over=hidden)


model = Model(product, {"tok": 8, "hidden": 4, "out": 16})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    placement = Placement(model, chips, {"chip": "hidden"})
    placement.compile().show("product.html")
