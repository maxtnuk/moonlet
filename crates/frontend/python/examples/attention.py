"""Attention with two heads, divided over two chips."""

import numpy as np

from moonlet.model import build
from moonlet.ops import dot, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology
from moonlet.weights import Params


class Attn[hidden, head, hd](Params):
    q: {hidden, head, hd}
    k: {hidden, head, hd}
    v: {hidden, head, hd}
    o: {head, hd, hidden}


def attention[tok, hidden, head, hd, t](
    x: {tok, hidden},
    p: Attn[hidden, head, hd],
    scale: float,
) -> {tok, hidden}:
    q = dot(x, p.q, over=hidden)
    # the tokens that are looked at: the same ones, under another name
    k = rename(dot(x, p.k, over=hidden), tok, to=t, until=tok)
    v = rename(dot(x, p.v, over=hidden), tok, to=t, until=tok)
    seen = softmax(dot(q, k, over=hd) * scale, over=t)
    return dot(dot(seen, v, over=t), p.o, over=(head, hd))


# four numbers for each head, so the scores are divided by the square root of 4
sizes = {"tok": 6, "hidden": 8, "head": 2, "hd": 4}
model = build(attention, sizes, scale=sizes["hd"] ** -0.5)
chips = Topology("chip", node=Level(2, "nvswitch"))
# each chip gets one head
placement = Placement(model, chips, {"chip": "head"})


def in_numpy(x, q, k, v, o):
    q, k, v = (np.einsum("th,hnd->tnd", x, w) for w in (q, k, v))
    scores = np.einsum("tnd,snd->nts", q, k) / np.sqrt(4)
    # no token sees a later one
    scores[:, np.triu(np.ones((6, 6), bool), 1)] = -np.inf
    seen = np.exp(scores) / np.exp(scores).sum(axis=2, keepdims=True)
    return np.einsum("nts,snd,ndh->th", seen, v, o)


if __name__ == "__main__":
    plan = compile(placement)
    plan.show("attention.html")

    random = np.random.default_rng(0)
    x = random.normal(size=(6, 8)).astype("float32")
    q, k, v = random.normal(size=(3, 8, 2, 4)).astype("float32")
    o = random.normal(size=(2, 4, 8)).astype("float32")
    with plan.start(p_q=q, p_k=k, p_v=v, p_o=o) as devices:
        y = np.asarray(devices.run(x=x))
    print(y.shape, np.allclose(y, in_numpy(x, q, k, v, o), atol=1e-5))
