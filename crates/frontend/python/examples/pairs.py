"""The model of small_mlp.py on four chips, and two faster links between some of them."""

from small_mlp import model

from moonlet.cost import Hardware, estimate
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

four = Topology("chip").group("node", 4, "pcie", bw=64)
pairs = four.edge("chip[0]", "chip[1]", "nvlink", bw=900).edge("chip[2]", "chip[3]", "nvlink", bw=900)

# two such nodes
racks = (
    Topology("chip")
    .group("node", 4, "pcie", bw=64)  # four chips make a node
    .group("rack", 2, "ib", bw=50)  # two nodes make a rack
    .edge("chip[n, 0]", "chip[n, 1]", "nvlink", bw=900)  # two chips of each node
    .edge("chip[n, 2]", "chip[n, 3]", "nvlink", bw=900)  # and the other two
)

# made-up numbers, and only the bandwidth of the links counts
HARDWARE = Hardware(muls_per_s=1e14, memory_bytes_per_s=2e12, latency={"pcie": 0, "nvlink": 0, "ib": 0})

if __name__ == "__main__":
    for name, chips in (("four", four), ("pairs", pairs), ("racks", racks)):
        plan = compile(Placement(model, chips, {"chip": "ffn"}))
        plan.show(f"{name}.html")
        for t in estimate(plan, HARDWARE).instructions:
            if t.kind == "all_reduce" and t.seconds:
                print(f"{name}: {t.at} {t.seconds * 1e9:.2f} ns")
