# A cache of keys and values

One new token is written into a cache with 8 places, and attends to all tokens so far. `kc[ctx=slot <- k]` is the cache with `k` at the place `slot`:

```console
$ cp -r examples/short/cache my-cache && cd my-cache
$ cat cache.logical.moonlet
dim tok:1, ctx:8, head:2, hd:4

decode(q : {tok, head, hd}, k : {tok, head, hd}, v : {tok, head, hd},
       kc : {ctx, head, hd}, vc : {ctx, head, hd}, slot : {tok} i32):
  kc = kc[ctx=slot <- k]
  vc = vc[ctx=slot <- v]
  scores = q *[hd] rename(kc, ctx -> t where t <= slot[tok])
  y = softmax(scores, over=t) *[t] rename(vc, ctx -> t where t <= slot[tok])
  return y, kc, vc
```

The new caches are results. Without the last line, the compiler would gather them, and the next step would cut them again. With it, each chip keeps its heads:

```console
$ cat two-chips.place.moonlet
place decode on G:
  chip: head
  chip: kc.new.head, vc.new.head
$ moonlet compile . -o cache.system.moonlet
.: model cache, topology two-chips, placement two-chips
$ moonlet show cache.system.moonlet
cache.system.moonlet: 2 devices, all do the same

         devices 0 1
load     6 values, 308
compute  9: update ×2, rename ×2, matmul ×2, position, causal_inf, softmax
ag1      all_gather y  tok:1 head:2 hd:4, gives 16, holds 32  among 0 1
return   y, kc.new, vc.new

in all   nvswitch ×1, gives 16, makes 32
held     436, at e1
```

```console
$ moonlet show cache.system.moonlet --html cache.html
cache.html: open it in a browser
```

<!-- page: cache.html -->

- **step 1**: `chip:e1` puts the new `k` into `kc`. Each chip has the places of one head, `head:2/chip`.
- **step 4**: `chip:m1` compares `q` with all 8 places, and `chip:e5` in **step 6** hides those that are not used yet.
- **step 10**: `nvswitch:ag1` joins the heads of `y`. The caches stay where they are.

Only `y` is communicated. `kc.new` is the new value of `kc`: a result with the name of an input [gets `.new`](../placements/names.md).

- **To run it token by token,** with the cache in the memory of the chips: [Run a model for every token](../python/run.md).
- `ctx` has a fixed size here. `slot` says how much of it is used, and `where t <= slot[tok]` hides the rest.
- To divide `ctx` or `tok` instead is possible, but then the chips have to exchange keys and values.
