# Write an attention layer

```python
class Attn[hidden, head, hd](Params):
    q: {hidden, head, hd}
    k: {hidden, head, hd}
    v: {hidden, head, hd}
    o: {head, hd, hidden}


def attention[tok, hidden, head, hd, t](
    x: {tok, hidden},
    p: Attn[hidden, head, hd],
    scale: float,
) -> {tok, hidden}:
    q = dot(x, p.q, over=hidden)
    # the tokens that are looked at: the same ones, under another name
    k = rename(dot(x, p.k, over=hidden), tok, to=t, until=tok)
    v = rename(dot(x, p.v, over=hidden), tok, to=t, until=tok)
    seen = softmax(dot(q, k, over=hd) * scale, over=t)
    return dot(dot(seen, v, over=t), p.o, over=(head, hd))
```

- **`dot(x, p.q, over=hidden)`** makes the queries: `head` and `hd` come from the weight. `over=(head, hd)` sums over both.
- **The tokens are needed twice,** so `rename` calls those of `k` and `v` `t`. `until=tok` hides later tokens; without it, every token sees all.
- **`softmax`** goes along the renamed axis, `over=t`.
- **`scale`** is a setting, here `hd**-0.5` with the number for `hd`.

[Attention, divided by heads](../examples/attention.md) runs it on two chips. `moonlet.layers` has [an attention that is ready](../python/layers.md#layers-that-are-ready).

## The text of it

```console
$ cp crates/frontend/python/examples/attention.py .
$ python -c "
> from attention import model
> print(model.text, end='')"
dim tok:6, hidden:8, head:2, hd:4

params Attn:
  q : {hidden, head, hd}
  k : {hidden, head, hd}
  v : {hidden, head, hd}
  o : {head, hd, hidden}

attention(x : {tok, hidden}, p : Attn) -> {tok, hidden}:
  q = x *[hidden] p.q
  k = rename(x *[hidden] p.k, tok -> t where t <= tok)
  v = rename(x *[hidden] p.v, tok -> t where t <= tok)
  seen = softmax((q *[hd] k) * 0.5, over=t)
  return seen *[t] v *[head, hd] p.o
```

`params` is the class with the weights, and `*[hidden]` a `dot`. `tok -> t where t <= tok` is the `rename` with `until=tok`: the *condition*. The setting is a number now.

## What a condition does

The cells that a `tok` does not see do not exist for it. A `softmax` or an `amax` over `t`, or a sum `*[t]`, goes only over the others, whatever was computed for each cell before. `moonlet compile` does this for `<=`, and needs one operand there that has both axes, as the scores of an attention do. It stops at anything else that puts cells together along `t`, at a result that still has such cells, and at `same=` of a `rename`.
