"""What a Gemma of one layer should compute, and how it is divided: python plan.py logs/wrong"""

import sys

from moonlet.dtypes import i32
from moonlet.model import build
from moonlet.ops import Tensor, dot, op, rename, rmsnorm, rotate_half, softmax, take
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


@op("x{*} -> {*}")
def act(x: Tensor): ...


def gemma[b, tok, t, hidden, head, hd, ffn, vocab](
    ids: {b, tok} @ i32, embed: {vocab, hidden}, cos: {tok, hd}, sin: {tok, hd},
    norm1: {hidden}, q: {head, hd, hidden}, k: {head, hd, hidden}, v: {head, hd, hidden}, out: {hidden, head, hd},
    norm2: {hidden}, gate: {ffn, hidden}, up: {ffn, hidden}, down: {hidden, ffn},
    norm3: {hidden}, unembed: {vocab, hidden},
) -> {b, tok, vocab}:
    x = take(embed, ids, over=vocab) * 6**0.5
    h = rmsnorm(x, over=hidden, eps=1e-5) * (norm1 + 1)
    qs = dot(h, q, over=hidden)
    qs = qs * cos + rotate_half(qs, axis=hd) * sin
    ks = dot(h, k, over=hidden)
    ks = ks * cos + rotate_half(ks, axis=hd) * sin
    p = softmax(dot(qs, rename(ks, tok, to=t, until=tok), over=hd) * 0.5, over=t)
    a = dot(p, rename(dot(h, v, over=hidden), tok, to=t), over=t)
    x = x + dot(a, out, over=(head, hd))
    h = rmsnorm(x, over=hidden, eps=1e-5) * (norm2 + 1)
    x = x + dot(act(dot(h, gate, over=hidden)) * dot(h, up, over=hidden), down, over=ffn)
    return dot(rmsnorm(x, over=hidden, eps=1e-5) * (norm3 + 1), unembed, over=hidden)


model = build(gemma, {"b": 1, "tok": 5, "hidden": 6, "head": 2, "hd": 4, "ffn": 12, "vocab": 10})
chips = Topology("chip").group("node", 2, "nvlink")
plan = compile(Placement(model, chips, {"chip": ["head", "ffn"]}))

if __name__ == "__main__":
    answer = plan.follow(sys.argv[1], inputs="inputs")
    print(answer)
    sys.exit(not answer)
