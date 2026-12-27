# A cache of keys and values

One new token is written into a cache with 8 places, and attends to all tokens so far. The cache stays on two chips.

This is the model, with the placement:

```python
def decode[tok, ctx, head, hd, t](
    q: {tok, head, hd},
    k: {tok, head, hd},
    v: {tok, head, hd},
    kc: {ctx, head, hd},
    vc: {ctx, head, hd},
    slot: {tok} @ i32,
):
    kc = put(kc, slot, k, over=ctx)
    vc = put(vc, slot, v, over=ctx)
    keys = rename(kc, ctx, to=t, until=slot[tok])
    values = rename(vc, ctx, to=t, until=slot[tok])
    seen = softmax(dot(q, keys, over=hd), over=t)
    y = dot(seen, values, over=t)
    return y, kc, vc


model = Model(decode, {"tok": 1, "ctx": 8, "head": 2, "hd": 4})
chips = Topology("chip").group("node", 2, "nvswitch")

# each chip has one head, also of the new caches
placement = Placement(model, chips, {"chip": ["head", "kc.new.head, vc.new.head"]})
```

- **`put(kc, slot, k, over=ctx)`** is the cache with `k` at the place `slot`. A value never changes, so this is a new one, which is called `kc` again.
- **`@ i32`** says that `slot` has [whole numbers](../models/types.md).
- **`until=slot[tok]`** hides the places after `slot`, which are not used yet. `ctx` has a fixed size, and `slot` says how much of it is used.
- **The new caches are results.** A result with the name of an input gets `.new`, so they are `kc.new` and `vc.new` [in the placement](../placements/lines.md#names-of-the-results).
- **`"kc.new.head, vc.new.head"`** says that each chip keeps its head of them. Without it, the compiler would gather the new caches, and `start` would refuse the plan, because a cache has to be divided in the same way before and after a run.

## What the chips do for a token

<!-- page: cache.html at step 1 -->

- **step 1**: an `update` puts the new `k` into `kc`, and another one `v` into `vc`. Each chip has the places of one head.
- **step 3**: a `matmul` compares `q` with all 8 places.
- **step 4**: a `causal_inf` hides the places that are not used yet.
- **step 7**: an `all_gather` joins the heads of `y`. The caches stay where they are.

Only `y` is communicated: each chip sends its head, 4 numbers.

## Token by token

`start` gets the empty caches, and `run` gets what is new. `in_numpy` is the same without a cache: it looks at all tokens so far.

```python
    with plan.start(kc=empty, vc=empty) as devices:
        for n in range(5):
            y = np.asarray(devices.run(q=q[n], k=k[n], v=v[n], slot=[n]))
            expected = in_numpy(q[: n + 1, 0], k[: n + 1, 0], v[: n + 1, 0])
            print(n, y.shape, np.allclose(y[0], expected, atol=1e-5))
        cache = np.asarray(devices.read("kc"))
        print(np.array_equal(cache[:5], k[:, 0]), not cache[5:].any())
```

It prints:

<!-- run:
cp crates/frontend/python/examples/cache.py .
python cache.py
-->
```console
0 (1, 2, 4) True
1 (1, 2, 4) True
2 (1, 2, 4) True
3 (1, 2, 4) True
4 (1, 2, 4) True
True True
```

Five tokens went through, and each result is that of NumPy. The last line says that the cache has the five keys, and zeros in the places that are not used yet.

The new cache of one run is the cache of the next, and never leaves the chips. `devices.read` gives you a copy. [Run a model for every token](../running/tokens.md) has more about this.

To divide `ctx` or `tok` instead is possible, but then the chips have to exchange keys and values.

Try it: `python crates/frontend/python/examples/cache.py`, [the whole file](../../crates/frontend/python/examples/cache.py)
