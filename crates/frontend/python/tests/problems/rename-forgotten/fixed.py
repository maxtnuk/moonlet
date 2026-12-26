from moonlet.model import build
from moonlet.ops import dot, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Topology
from moonlet.weights import Params


class Heads[hidden, head, hd](Params):
    q: {head, hd, hidden}
    k: {head, hd, hidden}
    v: {head, hd, hidden}
    o: {hidden, head, hd}


def attention[tok, hidden, head, hd, t](x: {tok, hidden}, p: Heads[hidden, head, hd]) -> {tok, hidden}:
    q = dot(x, p.q, over=hidden)
    k = dot(x, p.k, over=hidden)
    v = dot(x, p.v, over=hidden)
    k = rename(k, tok, to=t)
    v = rename(v, tok, to=t)
    seen = softmax(dot(q, k, over=hd), over=t)
    return dot(dot(seen, v, over=t), p.o, over=(head, hd))


def block[tok, hidden, head, hd](x: {tok, hidden}, p: Heads[hidden, head, hd]) -> {tok, hidden}:
    return x + attention(x, p)


model = build(block, {"tok": 8, "hidden": 8, "head": 4, "hd": 2})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "head"}))
