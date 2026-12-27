"""Three helper functions, compared with NumPy."""

import numpy as np

from moonlet.model import Model
from moonlet.ops import exp, sqrt, sum, unflatten
from moonlet.placement import Placement
from moonlet.topology import Topology


# for each number, whatever the axes are
def damped(x: {...}) -> {...}:
    return x * exp(-x)


# along the axis that is called hd in the value too
def unit[hd](x: {hd, ...}) -> {hd, ...}:
    return x / sqrt(sum(x * x, over=hd))


# along the axis that is left besides tok, whatever its name is
def share[tok, a](x: {tok, a}) -> {tok, a}:
    return x / sum(x, over=a)


def layer[tok, wide, head, hd](x: {tok, wide}, y: {tok, head}) -> {tok, head, hd}:
    # head and hd are new, so they are made here: a function cannot return new axes
    h = unflatten(share(damped(x)), wide, to=(head, hd), sizes=(2, ...))
    return unit(h) * share(y)


model = Model(layer, {"tok": 4, "wide": 8, "head": 2})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    random = np.random.default_rng(0)
    x, y = (random.uniform(1, 2, size=s).astype("float32") for s in ((4, 8), (4, 2)))
    placement = Placement(model, chips, {"chip": "head"})
    with placement.compile().start() as devices:
        found = np.asarray(devices.run(x=x, y=y))

    h = x * np.exp(-x)
    h = (h / h.sum(1, keepdims=True)).reshape(4, 2, 4)
    h = h / np.sqrt((h * h).sum(2, keepdims=True))
    print(found.shape, np.allclose(found, h * (y / y.sum(1, keepdims=True))[:, :, None], atol=1e-5))
