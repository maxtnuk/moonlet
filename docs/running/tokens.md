# Run a model for every token

`start` starts one process on this computer for each device, and `run` can be called as often as you like. Weights and caches stay on the devices. This is a whole file:

```python
"""A model with a cache that stays on two chips, and is run for one token after the other."""

from moonlet.dtypes import i32
from moonlet.model import UpTo, build
from moonlet.ops import dot, outer, put, rename, softmax
from moonlet.placement import Placement, compile
from moonlet.topology import Topology

CLUSTER = Topology("chip").group("node", 2, "nvswitch", bw=900)

# each chip has half of the heads, also of the new cache
LINES = {"chip": ["head", "cache.new.head"]}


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
    model = build(decode, {"tok": UpTo(3), "head": 2, "h": 2, "ctx": 4})
    system = compile(Placement(model, CLUSTER, LINES))
    empty = [[[0.0] * 2] * 2] * 4
    with system.start(w=[[1, 2], [3, 4]], cache=empty) as p:
        for slot, x in enumerate([[1, 0], [0, 1], [1, 1]]):
            y = p.run(x=[x], slot=[slot])
            print(slot, [[round(n, 3) for n in head] for head in y.tolist()[0]])
        print(p.read("cache").tolist())
```

For each of three tokens it prints the slot and the result, and at the end the cache:

<!-- run: python crates/frontend/python/examples/decode.py -->
```console
0 [[1.0, 0.0], [3.0, 0.0]]
1 [[0.119, 1.762], [0.054, 3.928]]
2 [[0.755, 1.82], [2.86, 3.931]]
[[[1.0, 0.0], [3.0, 0.0]], [[0.0, 2.0], [0.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]]
```

- **What `start` gets stays** on the devices, and `run` gets the other inputs. A weight in a group is called as in the model, `p.gate`, and such a name goes in a dictionary: `system.start({"p.gate": gate}, cache=empty)`. The name in the plan, `p_gate=gate`, is right too. In a `Stack`, `p.layers.up@0` is the weight of the first layer.
- **A cache:** the result `cache.new` is the `cache` of the next run, and is not returned. For other names, `carry` has all pairs: `carry={"k": "kc"}` for the result `k` and the input `kc`. Such a result must be divided like its input, which `cache.new.head` above does. If the devices cannot divide the axis equally, both have padding, and it is in no result.
- **Values** are arrays of NumPy, or anything else that a `memoryview` can be made of, or numbers in lists. For a tensor of PyTorch, write `x.numpy()`. Nothing is rounded: a number that the element type does not have is refused, such as 0.1 for `f32`. Write `x.astype("float32")`.
- **Results** are `memoryview`s: `numpy.asarray(y)` makes an array without a copy. `bf16` comes back as `f32`.
- **A wrong input** raises `ValueError` or `TypeError`, and you can go on.
- **If a device fails,** `RuntimeError` says why, all devices end, and the caches are lost. Ctrl-C ends them too. `p.read("cache")` gives you a copy of a cache.
- **In Rust,** the crate [`moonlet-device`](../../crates/runtime/device/src/lib.rs) does the same.
- **It computes on the CPU**, to find out whether a model and its placement are right. It is not fast. For a device of another kind, name its program: `system.start(…, device_programs={"chip": "./my-device"})`. This is the option `--device-program` of [`moonlet run`](kinds.md); [`f32-memory`](../../examples/f32-memory) and [`cuda`](../../examples/cuda) are such programs.
- An input whose name is that of an argument, such as `limit` or `device_programs`, goes in the dictionary too.

Try it: `python crates/frontend/python/examples/decode.py`, [the whole file](../../crates/frontend/python/examples/decode.py)
