"""A cache whose pieces stay on the chips."""

from moonlet.model import build
from moonlet.ops import silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def step[kv, h](q: {kv, h}, kc: {kv, h}):
    kc = kc + q
    y = silu(kc)
    return y, kc


model = build(step, {"kv": 4, "h": 8})
chips = Topology("chip", node=Level(2, "nvswitch"))

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": ["kv", "kc.new.kv"]}))
    plan.show("divided.html")
    print(plan.text, end="")
