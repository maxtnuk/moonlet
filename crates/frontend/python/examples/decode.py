"""A model with a cache that stays on two chips, and is run for one token after the other."""

from moonlet.dtypes import i32
from moonlet.model import UpTo, build
from moonlet.ops import dot, outer, put, rename, softmax

TOPOLOGY = """\
level chip device
level node = chip × 2  nvswitch bw=900
"""

# each chip has half of the heads, also of the new cache
PLACEMENT = """\
place decode on G:
  chip: head
  chip: cache.new.head
"""


def decode[tok, head, h, ctx, t](
    x: {tok, h},
    w: {head, h},
    cache: {ctx, head, h},
    slot: {tok} @ i32,
):
    cache = put(cache, slot, outer(x, w), over=ctx)
    seen = rename(cache, ctx, to=t, until=slot[tok])
    y = dot(softmax(dot(x, seen, over=h), over=t), seen, over=t)
    return y, cache


if __name__ == "__main__":
    system = build(decode, {"tok": UpTo(3), "head": 2, "h": 2, "ctx": 4}).compile(TOPOLOGY, PLACEMENT)
    empty = [[[0.0] * 2] * 2] * 4
    with system.start(w=[[1, 2], [3, 4]], cache=empty) as p:
        for slot, x in enumerate([[1, 0], [0, 1], [1, 1]]):
            y = p.run(x=[x], slot=[slot])
            print(slot, [[round(n, 3) for n in head] for head in y.tolist()[0]])
        print(p.read("cache").tolist())
