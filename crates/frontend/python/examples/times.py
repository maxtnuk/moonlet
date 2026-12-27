"""A page with the estimated times of a plan. Nothing is run."""

from moonlet.cost import Hardware
from moonlet.model import Model
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology

# of an RTX 4060 Ti: Hardware.measure() finds out those of your GPU
GPU = Hardware(muls_per_s=6.01e12, memory_bytes_per_s=2.48e11, start=1.7e-6, latency={"pcie": 2.5e-6})


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


if __name__ == "__main__":
    model = Model(mlp, {"tok": 1024, "hidden": 1024, "ffn": 4096})
    chips = Topology("chip").group("node", 2, "pcie", bw=13.3)
    plan = Placement(model, chips, {"chip": "ffn"}).compile()
    plan.show("times.html", hardware=GPU)
