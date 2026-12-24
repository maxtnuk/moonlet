"""A page with the estimated times of a plan. Nothing is run."""

from moonlet.cost import Hardware
from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

# of an RTX 4060 Ti: Hardware.measure() finds out those of your GPU
GPU = Hardware(muls_per_s=6.01e12, memory_bytes_per_s=2.48e11, start=1.7e-6, latency={"pcie": 2.5e-6})


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


if __name__ == "__main__":
    model = build(mlp, {"tok": 1024, "hidden": 1024, "ffn": 4096})
    plan = compile(Placement(model, Topology("chip", node=Level(2, "pcie", bw=13.3)), {"chip": "ffn"}))
    plan.show("times.html", hardware=GPU)
