"""A matrix product and a bias on two chips, and the mistake of adding the bias on each."""

from pathlib import Path

import numpy as np

from moonlet.errors import ModelError
from moonlet.model import Plan, build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def layer[tok, h, c](x: {tok, h}, W: {h, c}, b: {c}) -> {tok, c}:
    s = dot(x, W, over=h)
    return s + b


model = build(layer, {"tok": 4, "h": 6, "c": 3})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "h"})

if __name__ == "__main__":
    plan = compile(placement)
    plan.show("bias.html")

    random = np.random.default_rng(0)
    x = random.normal(size=(4, 6)).astype("float32")
    W = random.normal(size=(6, 3)).astype("float32")
    b = random.normal(size=3).astype("float32")
    with plan.start(W=W, b=b) as devices:
        y = np.asarray(devices.run(x=x))
    print("the plan:", np.allclose(y, x @ W + b, atol=1e-5))

    # the mistake: each chip adds b to its part of the sum, and then the parts are added up
    parts = [x[:, half] @ W[half] + b for half in (slice(0, 3), slice(3, 6))]
    wrong = sum(parts)
    print("the mistake:", np.allclose(wrong, x @ W + b, atol=1e-5))
    print("too much:", np.round((wrong - y)[0], 3), "the bias:", np.round(b, 3))

    # a plan with the same mistake, which somebody wrote by hand
    try:
        Plan.of(Path("examples/reported-bugs/scalar-added-too-often/wrong.system.moonlet"))
    except ModelError as e:
        print("refused:", e.problems[0].message.split(": {")[0])
