import math

from moonlet.model import build
from moonlet.ops import dot, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def scores[tok, head, hd, t](q: {tok, head, hd}, k: {tok, head, hd}, n: int):
    k = rename(k, tok, to=t)
    return softmax(dot(q, k, over=hd) / math.sqrt(n), over=t)


model = build(scores, {"tok": 8, "head": 2, "hd": 4}, n=4)
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "head"}))
