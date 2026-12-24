"""Attention that keeps a matrix and not all tokens, divided in two ways over two chips."""

import numpy as np

from moonlet.model import build
from moonlet.ops import dot, exp, maximum, outer, sqrt, sum
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology
from moonlet.weights import Params


class Weights[hidden, head, key, val](Params):
    q: {hidden, head, key}
    k: {hidden, head, key}
    v: {hidden, head, val}
    fade: {hidden, head}
    out: {head, val, hidden}


# one token: S fades, the key and the value are written into it, and the query reads it
def attention[hidden, head, key, val](
    x: {hidden},
    S: {head, key, val},
    p: Weights[hidden, head, key, val],
):
    q = dot(x, p.q, over=hidden)
    k = dot(x, p.k, over=hidden)
    v = dot(x, p.v, over=hidden)
    fade = dot(x, p.fade, over=hidden)
    unit = k / sqrt(sum(k * k, over=key) + 1e-6)
    S = S * exp(maximum(fade, 0) * -1)
    # what S already says about this key is not written again
    S = S + outer(unit, v - dot(S, unit, over=key))
    y = dot(dot(S, q, over=key), p.out, over=(head, val))
    return y, S


model = build(attention, {"hidden": 8, "head": 4, "key": 3, "val": 2})
chips = Topology("chip", node=Level(2, "nvswitch"))

# each chip has half of the heads, and keeps its half of S for the next token
heads = Placement(model, chips, {"chip": ["head", "S.new.head"]})

# only the products with the weights are divided, and each gives back a whole value
products = "p.q.head, p.k.head, p.v.head, p.fade.head, p.out.hidden"
gathered = Placement(model, chips, {"chip": products, "q, k, v, fade ->": "whole"})


def in_numpy(xs, S, q, k, v, fade, out):
    for x in xs:
        key = np.einsum("i,ihk->hk", x, k)
        key /= np.sqrt((key * key).sum(axis=1, keepdims=True) + 1e-6)
        S = S * np.exp(-np.maximum(x @ fade, 0))[:, None, None]
        known = np.einsum("hkv,hk->hv", S, key)
        S = S + np.einsum("hk,hv->hkv", key, np.einsum("i,ihv->hv", x, v) - known)
    return np.einsum("hkv,i,ihk,hvo->o", S, x, q, out), S


if __name__ == "__main__":
    random = np.random.default_rng(0)
    xs = random.normal(size=(3, 8)).astype("float32")
    q, k = random.normal(size=(2, 8, 4, 3)).astype("float32")
    v = random.normal(size=(8, 4, 2)).astype("float32")
    fade = random.normal(size=(8, 4)).astype("float32")
    out = random.normal(size=(4, 2, 8)).astype("float32")
    empty = np.zeros((4, 3, 2), "float32")
    expected = in_numpy(xs, empty, q, k, v, fade, out)

    for name, placement in {"heads": heads, "gathered": gathered}.items():
        plan = compile(placement)
        plan.show(f"linear-{name}.html")
        with plan.start(p_q=q, p_k=k, p_v=v, p_fade=fade, p_out=out, S=empty) as devices:
            for x in xs:
                y = devices.run(x=x)
            found = y, devices.read("S")
        print(name, *(np.allclose(a, b, atol=1e-5) for a, b in zip(found, expected)))
