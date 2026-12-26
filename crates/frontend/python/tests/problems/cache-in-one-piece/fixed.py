from moonlet.dtypes import i32
from moonlet.model import build
from moonlet.ops import dot, put, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def decode[tok, ctx, head, hd, t](
    q: {tok, head, hd},
    k: {tok, head, hd},
    cache: {ctx, head, hd},
    slot: {tok} @ i32,
):
    cache = put(cache, slot, k, over=ctx)
    keys = rename(cache, ctx, to=t, until=slot[tok])
    y = dot(softmax(dot(q, keys, over=hd), over=t), keys, over=t)
    return y, cache


model = build(decode, {"tok": 1, "ctx": 8, "head": 2, "hd": 4})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": ["head", "cache.new.head"]}))

token = [[[1.0] * 4] * 2]
with plan.start(cache=[token[0]] * 8) as devices:
    y = devices.run(q=token, k=token, slot=[0])
