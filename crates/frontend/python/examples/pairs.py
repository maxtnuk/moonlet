"""The model of small_mlp.py on four chips, and faster links between some of them, or all."""

from small_mlp import model

from moonlet.cost import Hardware, estimate
from moonlet.placement import Placement
from moonlet.topology import Topology

four = Topology("chip").group("node", 4, "pcie", bw=64)
pairs = four.edges([(0, 1), (2, 3)], "nvlink", bw=900)

# every chip and the next one, and the last and the first
ring = four.edges([(c, (c + 1) % 4) for c in range(4)], "nvlink", bw=900)

# the chips 0 and 1 on one switch, and 2 and 3 on another
switches = four.add("sw", "switch", count=2).edges([(c, ("sw", c // 2)) for c in range(4)], "nvlink", bw=900)

# two nodes with pairs
racks = (
    Topology("chip")
    .group("node", 4, "pcie", bw=64)  # four chips make a node
    .group("rack", 2, "ib", bw=50)  # two nodes make a rack
    .edges([((..., 0), (..., 1)), ((..., 2), (..., 3))], "nvlink", bw=900)  # two pairs in each node
)

# made-up numbers, and only the bandwidth of the links counts
HARDWARE = Hardware(muls_per_s=1e14, memory_bytes_per_s=2e12, latency={"pcie": 0, "nvlink": 0, "ib": 0})

if __name__ == "__main__":
    plans = {
        "four": (four, "ffn"),
        "pairs": (pairs, "ffn"),
        "racks": (racks, "ffn"),
        "switches": (switches, "ffn"),
        "pairs, by token": (pairs, "tok"),
        "ring, by token": (ring, "tok"),
    }
    for name, (chips, axis) in plans.items():
        plan = Placement(model, chips, {"chip": axis}).compile()
        plan.show(f"{name}.html")
        for t in estimate(plan, HARDWARE).instructions:
            if t.kind in ("all_reduce", "all_gather") and t.seconds:
                print(f"{name}: {t.at} {t.seconds * 1e9:.2f} ns")
