"""The model of mlp.py on four chips: what each chip has of a weight, and what the chips send, for two placements."""

import re

from mlp import mlp

from moonlet.model import Model
from moonlet.placement import Placement
from moonlet.topology import Topology
from moonlet.view import show

if __name__ == "__main__":
    model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip").group("node", 2, "nvswitch", bw=900).group("rack", 2, "ib", bw=50)
    p = Placement(model, cluster, {"node": "tok"})
    plans = {}
    for axis in ("ffn", "hidden"):
        q = p | {"chip": axis}
        plans[axis] = q.compile()
        sent = re.findall(r"(\w+:\w+: all_\w+ \S+)", plans[axis].text)
        print(f"chip: {axis}", q.shape("p.up"), *sent, sep="\n  ")
    show(plans, "both.html")
