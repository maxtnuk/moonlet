"""One matrix product, whose sum is divided over two chips."""

from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def product[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}) -> {tok, out}:
    return dot(x, w, over=hidden)


model = build(product, {"tok": 8, "hidden": 4, "out": 16})
chips = Topology("chip", node=Level(2, "nvswitch"))

if __name__ == "__main__":
    compile(Placement(model, chips, {"chip": "hidden"})).show("product.html")
