"""Self-attention with one head, divided over two chips by tokens."""

import numpy as np
from small_mlp import chips

from moonlet.model import build
from moonlet.ops import dot, rename, softmax
from moonlet.placement import Placement, compile


def attention[tok, hidden, hd, t](
    x: {tok, hidden},
    q: {hidden, hd},
    k: {hidden, hd},
    v: {hidden, hd},
    scale: float,
) -> {tok, hd}:
    asked = dot(x, q, over=hidden)
    # every token looks at every other one, so these get another name for their axis
    keys = rename(dot(x, k, over=hidden), tok, to=t)
    values = rename(dot(x, v, over=hidden), tok, to=t)
    weights = softmax(dot(asked, keys, over=hd) * scale, over=t)
    return dot(weights, values, over=t)


model = build(attention, {"tok": 8, "hidden": 6, "hd": 4}, scale=4**-0.5)

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": "tok"}))
    plan.show("self-attention.html")

    random = np.random.default_rng(0)
    x = random.normal(size=(8, 6)).astype("float32")
    q, k, v = random.normal(size=(3, 6, 4)).astype("float32")
    with plan.start(q=q, k=k, v=v) as devices:
        y = np.asarray(devices.run(x=x))

    scores = np.exp((x @ q) @ (x @ k).T * 4**-0.5)
    print(y.shape, np.allclose(y, scores / scores.sum(axis=1, keepdims=True) @ (x @ v), atol=1e-5))
    print(*plan.gathers, sep="\n")
