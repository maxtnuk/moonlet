"""A mean and a layer norm, divided over two chips and compared with NumPy."""

import numpy as np

from moonlet.model import build
from moonlet.ops import rmsnorm, sum
from moonlet.placement import Placement
from moonlet.topology import Topology


# x.mean(-1). n is the size of hidden
def mean[tok, hidden](x: {tok, hidden}, n: int) -> {tok}:
    return sum(x, over=hidden) / n


# F.layer_norm(x, (n,), w, b)
def layer_norm[tok, hidden](x: {tok, hidden}, w: {hidden}, b: {hidden}, n: int) -> {tok, hidden}:
    return rmsnorm(x - mean(x, n), over=hidden, eps=1e-5) * w + b


model = build(layer_norm, {"tok": 4, "hidden": 6}, n=6)
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    random = np.random.default_rng(0)
    x, w, b = (random.normal(size=s).astype("float32") for s in ((4, 6), 6, 6))
    placement = Placement(model, chips, {"chip": "tok"})
    with placement.compile().start(w=w, b=b) as devices:
        found = np.asarray(devices.run(x=x))

    far = x - x.mean(-1, keepdims=True)
    print(np.allclose(found, far / np.sqrt((far * far).mean(-1, keepdims=True) + 1e-5) * w + b, atol=1e-5))
