"""The model of mlp.py on four chips: what each chip has of a weight, and what the chips send, for two placements."""

import re

from mlp import mlp

from moonlet.model import build
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    cluster = Topology("chip", node=Level(2, "nvswitch", bw=900), rack=Level(2, "ib", bw=50))
    p = Placement(model, cluster, {"node": "tok"})
    for axis in ("ffn", "hidden"):
        q = p | {"chip": axis}
        sent = re.findall(r"(\w+:\w+: all_\w+ \S+)", compile(q).text)
        print(f"chip: {axis}", q.shape("p.up"), *sent, sep="\n  ")
