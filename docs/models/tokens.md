# Keep a state from token to token

A model can keep a state, such as a cache or a matrix that every token changes. In Python, the model does one token: it gets the state and returns the new one. [Linear attention](../examples/linear-attention.md) and [A cache of keys and values](../examples/cache.md) are written like this, and the state stays on the devices between the runs.

## All tokens in one run

To compute all tokens at once, `repeat` can go [over the tokens](layers.md). **This is only in [the text of a model](../files/model.md),** and Python has no loop for it yet. Each call gets the entry of its token, also of a value that is computed:

<!-- run:
cp -r crates/frontend/logical/examples models && cd models
cat state.logical.moonlet
-->
```console
step(S, k, v):
  S = S * 0.5 + k * v
  return S, silu(S)

f(k : {tok:8, h:4}, v : {tok, h}, S : {h}):
  last, all = repeat step over tok (S ; k * 2, v)
  return all * v
```

<!-- run: moonlet check state.logical.moonlet | head -1 | diff - <(echo 'state.logical.moonlet: 0 mistakes, 0 warnings') -->

`S` goes from token to token, and `last` is what it is at the end. `all` has the second result of every step.

- **To stop after some tokens and go on later,** return `last`, and give it as `S` to the next run. A line in the placement [keeps its pieces on the devices](../placements/divided-results.md).
- **`moonlet compile`** writes the steps one by one, or [as a loop](../placements/loops.md#over-tokens) with `--loops`.
- **In a text, a cache** is `kc[ctx=slot <- k]`, which writes the new entries. In Python this is `put(kc, slot, k, over=ctx)`.
