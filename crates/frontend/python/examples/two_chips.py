"""The model of mlp.py for two chips, each with half of ffn."""

from mlp import mlp

from moonlet.model import build
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip", node=Level(2, "nvswitch", bw=900))
    print(compile(Placement(model, cluster, {"chip": "ffn"})).text, end="")
