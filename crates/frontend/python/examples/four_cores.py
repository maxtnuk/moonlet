"""The model of small_mlp.py on four cores: two boards with two cores each."""

from small_mlp import model

from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

cores = Topology(
    "core",
    board=Level(2, "bus", bw=100),
    rack=Level(2, "cable", bw=10),
)
placement = Placement(model, cores, {"board": "tok", "core": "ffn"})

if __name__ == "__main__":
    compile(placement).show("four-cores.html")
