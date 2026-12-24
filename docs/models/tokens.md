# Keep a state from token to token

`repeat` can also go [over the tokens](layers.md), for a model that keeps a state. Each call gets the entry of its token, also of a value that is computed:

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat state.logical.moonlet
step(S, k, v):
  S = S * 0.5 + k * v
  return S, silu(S)

f(k : {tok:8, h:4}, v : {tok, h}, S : {h}):
  last, all = repeat step over tok (S ; k * 2, v)
  return all * v
$ moonlet check state.logical.moonlet | head -1
state.logical.moonlet: 0 mistakes, 0 warnings
```

`S` goes from token to token, and `last` is what it is at the end. `all` has the second result of every step.

- **To stop after some tokens and go on later,** return `last`, and give it as `S` to the next run. A line in the placement [keeps its pieces on the devices](../placements/divided-results.md).
- **`moonlet compile`** writes the steps one by one, or [as a loop](../placements/loops.md#over-tokens) with `--loops`.
- **A cache of keys and values** is another way: `cache[ctx=slot <- k]` writes the new entries. [`decode.logical.moonlet`](../../crates/frontend/logical/examples/decode.logical.moonlet) is such a model.
