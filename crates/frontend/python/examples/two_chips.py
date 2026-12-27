"""The model of mlp.py for two chips, each with half of ffn."""

from mlp import mlp

from moonlet.model import Model
from moonlet.placement import Placement
from moonlet.topology import Topology

if __name__ == "__main__":
    model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip").group("node", 2, "nvswitch", bw=900)
    plan = Placement(model, cluster, {"chip": "ffn"}).compile()
    print(plan.text, end="")
