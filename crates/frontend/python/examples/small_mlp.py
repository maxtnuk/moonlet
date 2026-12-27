"""A small model, divided over the chips of a node."""

import numpy as np

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


# the model: what is computed
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    up: {hidden, ffn},
    down: {ffn, hidden},
) -> {tok, hidden}:
    wide = silu(dot(x, up, over=hidden))
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})

# the devices: a node of 2 chips, joined by a link
chips = Topology("chip").group("node", 2, "nvswitch")

# the placement: each chip gets a piece of ffn
placement = Placement(model, chips, {"chip": "ffn"})

if __name__ == "__main__":
    plan = compile(placement)
    print(plan)
    plan.show("mlp.html")

    # run it on this computer, with a process for each chip
    random = np.random.default_rng(0)
    x = random.normal(size=(8, 4)).astype("float32")
    up = random.normal(size=(4, 16)).astype("float32")
    down = random.normal(size=(16, 4)).astype("float32")
    with plan.start(up=up, down=down) as devices:
        y = np.asarray(devices.run(x=x))

    # the same without dividing anything
    h = x @ up
    print(y.shape, np.allclose(y, h / (1 + np.exp(-h)) @ down, atol=1e-5))
