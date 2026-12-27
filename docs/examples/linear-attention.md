# Linear attention

This layer keeps one matrix `S` for each head instead of all keys and values, and every token changes it a little. There are two natural ways to divide it over two chips. One sends almost three times as much as the other.

This is the model, for one token, and the two placements:

```python
# one token: S fades, the key and the value are written into it, and the query reads it
def attention[hidden, head, key, val](
    x: {hidden},
    S: {head, key, val},
    p: Weights[hidden, head, key, val],
):
    q = dot(x, p.q, over=hidden)
    k = dot(x, p.k, over=hidden)
    v = dot(x, p.v, over=hidden)
    fade = dot(x, p.fade, over=hidden)
    unit = k / sqrt(sum(k * k, over=key) + 1e-6)
    S = S * exp(maximum(fade, 0) * -1)
    # what S already says about this key is not written again
    S = S + outer(unit, v - dot(S, unit, over=key))
    y = dot(dot(S, q, over=key), p.out, over=(head, val))
    return y, S


model = Model(attention, {"hidden": 8, "head": 4, "key": 3, "val": 2})
chips = Topology("chip").group("node", 2, "nvswitch")

# each chip has half of the heads, and keeps its half of S for the next token
heads = Placement(model, chips, {"chip": ["head", "S.new.head"]})

# only the products with the weights are divided, and each gives back a whole value
products = "p.q.head, p.k.head, p.v.head, p.fade.head, p.out.hidden"
gathered = Placement(model, chips, {"chip": products, "q, k, v, fade ->": "whole"})
```

`p` has the five weights: `q`, `k`, `v`, `fade` and `out`. `S` comes in and goes out, so the result of one token is the input of the next.

Both are right. After three tokens, `y` and `S` are the same as with NumPy:

<!-- run:
cp crates/frontend/python/examples/linear_attention.py .
python linear_attention.py
-->
```console
heads True True
gathered True True
```


## By heads

Each chip has half of the heads. `S.new` is the `S` that goes out, and `"S.new.head"` says that each chip keeps its half of it.

<!-- page: linear-heads.html at step 10 -->

- **step 2**: a `mul` reads `k`, half of the heads.
- **step 10**: an `add` makes `S.new`. Each chip makes its half, and keeps it.
- **step 13**: an `all_reduce` adds the two parts of `y`. This is all that the chips send.

## Layer by layer

Only the products with the weights are divided, and each gives back a whole value. This is what comes out if every linear layer is divided by itself. `"q, k, v, fade ->": "whole"` means that both chips get all of these four.

<!-- page: linear-gathered.html at step 2 -->

- **step 2**: an `all_gather` each joins the halves of `q`, `k`, `v` and `fade`. None waits for another, but the link still does one after the other.
- **step 7**: a `div` makes `unit`. From here on, both chips compute the same, with all four heads.
- **step 11**: an `add` makes `S.new`, all of it on both chips.
- **step 14**: another `all_gather` joins the halves of `y`.

## What each chip sends for a token

| Placement | What | Numbers | Bytes | Of `S` on each chip |
|---|---|---|---|---|
| `heads` | its part of the sum `y` | 8 | 32 | half |
| `gathered` | its halves of `q`, `k`, `v`, `fade` and `y` | 6 + 6 + 4 + 2 + 4 = 22 | 88 | all |

- **Why:** a head needs nothing from another head until the last product, which sums over them. So dividing by heads leaves one communication.
- **It depends on the sizes.** With few or small heads and a large `hidden`, gathering can be less.
- **The compiler does not choose.** It does what the placement says.

The [README of the example](../../examples/linear-attention/README.md) has the same model as a file, and counts the bytes with a command.

Try it: `python crates/frontend/python/examples/linear_attention.py`, [the whole file](../../crates/frontend/python/examples/linear_attention.py)
