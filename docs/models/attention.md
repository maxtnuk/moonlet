# Write an attention layer

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat attention.logical.moonlet
# Attention with several heads, in which each token sees itself and those before it.
dim tok:8, hidden:16, head:4, hd:4

params Attn:
  q, k, v : {hidden, head, hd}
  o       : {head, hd, hidden}

attention(x : {tok, hidden}, p : Attn):
  q = x *[hidden] p.q
  k = rename(x *[hidden] p.k, tok -> t where t <= tok)
  v = rename(x *[hidden] p.v, tok -> t where t <= tok)
  scores = (q *[hd] k) / sqrt(size(hd))
  return softmax(scores, over=t) *[t] v *[head, hd] p.o
```

- `*[hidden]` multiplies and sums over `hidden`. With two axes, `*[head, hd]`, it sums over both.
- The scores need the tokens twice, so `rename` calls those of `k` and `v` `t`. `where t <= tok` hides later tokens; without it, every token sees all.
- `softmax` goes along the renamed axis, `over=t`.

## What a condition does

The cells that a `tok` does not see do not exist for it. A `softmax` or an `amax` over `t`, or a sum `*[t]`, goes only over the others, whatever was computed for each cell before. `moonlet compile` does this for `<=`, and needs one operand there that has both axes, as the scores of an attention do. It stops at anything else that puts cells together along `t`, at a result that still has such cells, and at `same`.
