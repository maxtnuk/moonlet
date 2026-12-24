"""The model of small_mlp.py on four chips, and faster links between some of them, or all."""

from small_mlp import model

from moonlet.cost import Hardware, estimate
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

four = Topology("chip").group("node", 4, "pcie", bw=64)
pairs = four.edge("chip[0]", "chip[1]", "nvlink", bw=900).edge("chip[2]", "chip[3]", "nvlink", bw=900)

# every chip and the next one, and the last and the first
ring = four
for c in range(4):
    ring = ring.edge(f"chip[{c}]", f"chip[{(c + 1) % 4}]", "nvlink", bw=900)

# two nodes with pairs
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
    plans = {
        "four": (four, "ffn"),
        "pairs": (pairs, "ffn"),
        "racks": (racks, "ffn"),
        "pairs, by token": (pairs, "tok"),
        "ring, by token": (ring, "tok"),
    }
    for name, (chips, axis) in plans.items():
        plan = compile(Placement(model, chips, {"chip": axis}))
        plan.show(f"{name}.html")
        for t in estimate(plan, HARDWARE).instructions:
            if t.kind in ("all_reduce", "all_gather") and t.seconds:
                print(f"{name}: {t.at} {t.seconds * 1e9:.2f} ns")
