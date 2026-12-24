"""A mixture of experts on two chips, written in two ways that give the same values."""

import numpy as np

from moonlet.model import build
from moonlet.ops import Axis, dot, op, rename, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Params, Tensor


class Experts[expert, ffn, hidden](Params):
    gate: {expert, ffn, hidden}
    up: {expert, ffn, hidden}
    down: {expert, hidden, ffn}


class Moe[route, expert, ffn, hidden](Params):
    router: {route, hidden}
    experts: Experts[expert, ffn, hidden]


@op("x{*, over} n=number -> {*, over} whole over")
def top_softmax(x: Tensor, *, over: Axis, n: int): ...


@op(
    "share{*, over}, x{*, hid}, gate{over, wide, hid}, up{over, wide, hid}, down{over, hid, wide} "  # goes in
    "-> {*, hid} sum over, sum wide, whole hid"  # comes out
)
def experts(
    share: Tensor,
    x: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    *,
    over: Axis,
    hid: Axis,
    wide: Axis,
): ...


# every expert computes every token, and the share of most of them is 0
def every[tok, hidden, route, expert, ffn](
    x: {tok, hidden},
    p: Moe[route, expert, ffn, hidden],
) -> {tok, hidden}:
    e = p.experts
    best = top_softmax(dot(x, p.router, over=hidden), over=route, n=2)
    share = rename(best, route, to=expert)
    wide = silu(dot(x, e.gate, over=hidden)) * dot(x, e.up, over=hidden)
    return dot(wide * share, e.down, over=(expert, ffn))


# an operation of its own leaves out the experts with the share 0
def chosen[tok, hidden, route, expert, ffn](
    x: {tok, hidden},
    p: Moe[route, expert, ffn, hidden],
) -> {tok, hidden}:
    e = p.experts
    best = top_softmax(dot(x, p.router, over=hidden), over=route, n=2)
    share = rename(best, route, to=expert)
    return experts(share, x, e.gate, e.up, e.down, over=expert, hid=hidden, wide=ffn)


sizes = {"tok": 6, "hidden": 8, "route": 8, "expert": 8, "ffn": 12}
chips = Topology("chip").group("node", 2, "nvswitch")


def in_numpy(x, router, gate, up, down):
    y = np.zeros_like(x)
    for row, scores in enumerate(x @ router.T):
        best = np.argsort(-scores)[:2]
        share = np.exp(scores[best]) / np.exp(scores[best]).sum()
        for s, e in zip(share, best):
            g = gate[e] @ x[row]
            y[row] += s * down[e] @ (g / (1 + np.exp(-g)) * (up[e] @ x[row]))
    return y


if __name__ == "__main__":
    # the weights of the example in the repository
    names = ("router", "experts_gate", "experts_up", "experts_down")
    weights = {f"p_{n}": np.load(f"examples/moe/inputs/p_{n}.npy") for n in names}
    x = np.load("examples/moe/inputs/x.npy")
    for model in (every, chosen):
        plan = compile(Placement(build(model, sizes), chips, {"chip": "expert"}))
        plan.show(f"moe-{model.__name__}.html")
        # top_softmax and experts are computed by a program of the example
        programs = {"chip": "moe-target/debug/moe"}
        with plan.start(weights, device_programs=programs) as devices:
            y = np.asarray(devices.run(x=x))
        same = np.allclose(y, in_numpy(x, *weights.values()), atol=1e-5)
        print(model.__name__, y.shape, same)
