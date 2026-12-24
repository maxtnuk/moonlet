"""A convolution of 3 × 3 on two chips, divided by the channels that come out or go in."""

import numpy as np

from moonlet.model import build
from moonlet.ops import dot, window
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def conv[n, into, out, row, col, a, b](
    x: {n, into, row, col},
    w: {out, into, a, b},
) -> {n, row, col, out}:
    rows = window(x, row, to=(row, a), before=1, after=1)
    both = window(rows, col, to=(col, b), before=1, after=1)
    return dot(both, w, over=(into, a, b))


model = build(conv, {"n": 2, "into": 4, "out": 4, "row": 8, "col": 8, "a": 3, "b": 3})
chips = Topology("chip", node=Level(2, "nvswitch"))


def in_numpy(x, w):
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    both = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
    return np.einsum("nircab,oiab->nrco", both, w)


if __name__ == "__main__":
    random = np.random.default_rng(0)
    x = random.normal(size=(2, 4, 8, 8)).astype("float32")
    w = random.normal(size=(4, 4, 3, 3)).astype("float32")
    for axis in ("out", "into"):
        plan = compile(Placement(model, chips, {"chip": axis}))
        plan.show(f"conv-{axis}.html")
        with plan.start(w=w) as devices:
            y = np.asarray(devices.run(x=x))
        print(axis, y.shape, np.allclose(y, in_numpy(x, w), atol=1e-5))
