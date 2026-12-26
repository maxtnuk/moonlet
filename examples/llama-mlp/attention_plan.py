"""What attention.py should compute, and how it is divided: python attention_plan.py logs/attention"""

import sys

from moonlet.model import build
from moonlet.ops import dot, rename, silu, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Params


class Layer[hidden, head, hd, ffn](Params):
    q: {head, hd, hidden}
    k: {head, hd, hidden}
    v: {head, hd, hidden}
    o: {hidden, head, hd}
    up: {ffn, hidden}
    down: {hidden, ffn}


def layer[tok, hidden, head, hd, ffn, t](
    x: {tok, hidden}, p: Layer[hidden, head, hd, ffn], scale: float
) -> {tok, hidden}:
    q = dot(x, p.q, over=hidden)
    k = rename(dot(x, p.k, over=hidden), tok, to=t, until=tok)
    v = rename(dot(x, p.v, over=hidden), tok, to=t, until=tok)
    seen = softmax(dot(q, k, over=hd) * scale, over=t)
    x = x + dot(dot(seen, v, over=t), p.o, over=(head, hd))
    return x + dot(silu(dot(x, p.up, over=hidden)), p.down, over=ffn)


# the sizes of the whole layer, not of a rank
model = build(layer, {"tok": 5, "hidden": 8, "head": 4, "hd": 3, "ffn": 20}, scale=3**-0.5)
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": ["head", "ffn"]})

if __name__ == "__main__":
    answer = compile(placement).follow(sys.argv[1], inputs="attention_inputs")
    print(answer)
    sys.exit(not answer)
