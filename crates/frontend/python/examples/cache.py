"""A cache of keys and values that stays on two chips, for one token after the other."""

import numpy as np

from moonlet.dtypes import i32
from moonlet.model import build
from moonlet.ops import dot, put, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


def decode[tok, ctx, head, hd, t](
    q: {tok, head, hd},
    k: {tok, head, hd},
    v: {tok, head, hd},
    kc: {ctx, head, hd},
    vc: {ctx, head, hd},
    slot: {tok} @ i32,
):
    kc = put(kc, slot, k, over=ctx)
    vc = put(vc, slot, v, over=ctx)
    keys = rename(kc, ctx, to=t, until=slot[tok])
    values = rename(vc, ctx, to=t, until=slot[tok])
    seen = softmax(dot(q, keys, over=hd), over=t)
    y = dot(seen, values, over=t)
    return y, kc, vc


model = build(decode, {"tok": 1, "ctx": 8, "head": 2, "hd": 4})
chips = Topology("chip", node=Level(2, "nvswitch"))

# each chip has one head, also of the new caches
placement = Placement(model, chips, {"chip": ["head", "kc.new.head, vc.new.head"]})


def in_numpy(q, k, v):
    """The last token of `q` looks at all tokens of `k`."""
    scores = np.exp(np.einsum("nd,tnd->nt", q[-1], k))
    return np.einsum("nt,tnd->nd", scores / scores.sum(axis=1, keepdims=True), v)


if __name__ == "__main__":
    plan = compile(placement)
    plan.show("cache.html")

    random = np.random.default_rng(0)
    q, k, v = random.normal(size=(3, 5, 1, 2, 4)).astype("float32")
    empty = np.zeros((8, 2, 4), "float32")
    with plan.start(kc=empty, vc=empty) as devices:
        for n in range(5):
            y = np.asarray(devices.run(q=q[n], k=k[n], v=v[n], slot=[n]))
            expected = in_numpy(q[: n + 1, 0], k[: n + 1, 0], v[: n + 1, 0])
            print(n, y.shape, np.allclose(y[0], expected, atol=1e-5))
        cache = np.asarray(devices.read("kc"))
        print(np.array_equal(cache[:5], k[:, 0]), not cache[5:].any())
