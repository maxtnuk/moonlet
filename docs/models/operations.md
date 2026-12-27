# All operations

The functions are imported from `moonlet.ops`. The second column is what [the text of a model](../files/model.md) has for them.

| Python | In the text | Meaning |
|---|---|---|
| `dot(a, b, over=hidden)` | `a *[hidden] b` | Multiplies and sums over an axis, or over several: `over=(kv, hd)`, `*[kv, hd]`. The matrix product. |
| `a * b`, `a / b`, `a + b`, `a - b` | the same | For each cell. One side has to have all axes of the other. |
| `x * 0.5`, `x * cfg.hd**-0.5`, `1 - x`, `1 / x`, `-x` | `x * 0.5`, `x / sqrt(size(hd))`, `1 - x`, `1 / x` | One side can be a [number](numbers.md) or a setting. `2 / x` is `1 / x` and then times 2, as in PyTorch. `x * math.inf` and `math.inf / x` are refused. |
| `outer(a, b)` | the same | Each cell of `a` with each of `b`: `{tok}` and `{j}` give `{tok, j}`. Along an axis that both have, only matching cells: `{i, x}` and `{i, y}` give `{i, x, y}`. The axes of `a` come first. |
| `position(tok)` | the same | The number of each entry of an axis, from 0, as whole numbers: `convert(position(tok), to=f32)`. The axis must exist already. If it is divided, every device gets the numbers of its own entries. |
| `maximum(a, b)`, `minimum(a, b)` | the same | The larger and the smaller one, for each cell. One side has to have all axes of the other, or be a number: `maximum(x, 0)` is what is often called relu. In Python also `-math.inf`. |
| `sum(x, over=t)` | the same | The cells along `t` added up. `t` is gone from the result. Import it: Python has another `sum`. |
| `amax(x, over=t)` | the same | The largest cell along `t`, which is gone from the result. If `t` is divided, its pieces are gathered first. |
| `silu(x)`, `exp(x)`, `log(x)`, `erf(x)`, `sqrt(x)`, `cos(x)`, `sin(x)`, `softmax(x, over=t)`, `rmsnorm(x, over=hidden)`, `rotate_half(x, over=hd)` | the same | As their names say. `rmsnorm` can also have `eps=1e-6`, a number or a setting; without it, `eps` is 1e-5. `rotate_half` makes (−b, a) of the halves (a, b). |
| `sort(x, over=t)` | the same, with an `op` line | The cells along `t`, the smallest first and NaN last: `[2, 9, 5]` → `[2, 5, 9]`. For the largest first, write `-sort(-x, over=t)`. |
| `v, i = topk(x, over=t, k=2, to=best)` | `v, i = topk(x, over=t, k=best:2)` | The two largest along `t`, the largest first, and where they were, as `i32`. Both have the new axis `best` in the place of `t`. Of equal cells, the first one comes first. |
| `rename(k, tok, to=t)` | `rename(k, tok -> t)` | The same values, with another name for an axis. |
| `rename(k, tok, to=t, until=tok)` | `rename(k, tok -> t where t <= tok)` | The same, but each `tok` sees only the `t` up to itself. Also `until=slot[tok]` and `same=doc`, in the text `t <= slot[tok]` and `same doc(tok, t)`, joined with `and`. |
| `unflatten(x, hidden, to=(head, hd), sizes=(4, ...))` | `unflatten(x, hidden -> head:4, hd)` | One axis becomes several, the first of which counts most: with `hd` 2, entry i of `hidden` is entry i / 2 of `head` and i % 2 of `hd`. `...`, or a size that is left out, follows from the others. |
| `flatten(h, (head, hd), to=hidden)` | `flatten(h, head, hd -> hidden)` | The other way round. The new axis stands where the first one stood. |
| `a, b = cut(m, mix, to=(pre, rest), sizes=(4, ...))` | `a, b = cut(m, mix -> pre:4, rest)` | Neighbouring parts of an axis, from its beginning, each a value of its own. Together they are all of `mix`, so name also a part that nothing reads. One size can be `...`, or left out. |
| `join((near, far), (win, pick), to=at)` | `join(near, far, win, pick -> at)` | One after the other along an axis, with the axis of each. Their other axes and element types are the same. `at` stands where `win` stood. |
| `window(x, tok, to=(tok, k), size=4, before=3)` | `window(x, tok -> tok, k:4, before=3)` | For each `tok`, itself and the 3 before it, along the new axis `k`: what a convolution, pooling or a sliding attention reads. Also with `stride`, `dilation` and `after`. [Where there is nothing](windows.md), a sum counts 0, and `amax` and `softmax` skip it. |
| `take(table, ids, over=vocab)` | `table[vocab=ids]` | For each number in `ids`, that entry of `vocab`. `ids` has whole numbers: `ids: {tok} @ i32`. An axis that both have pairs, as in `a * b`: with `ids` of `{b, tok}`, each `b` reads its own part of a table `{b, vocab, hidden}`. |
| `take(y, 0, over=r)` | `y[r=0]` | One entry of `r`, counted from 0; `-1` is the last one, and `-2` the one before it. The plan has the number from the start. After `y = unflatten(x, tok, to=(j, r), sizes=(..., 2))` it is every second entry of `tok`. |
| `put(cache, slot, k, over=ctx)` | `cache[ctx=slot <- k]` | `cache` with the entries `slot` replaced by `k`. An axis that `cache` and `slot` both have pairs here too. |
| `convert(x, to=bf16)` | the same | The same values, with another [element type](types.md). |

`sort` is not a standard instruction, and neither is [an operation of your own](own-operations.md). If a model calls one, `Model` also writes its `op` line, and a device program must [compute it](../extending/instruction.md).

## What `until` does

The cells that a `tok` does not see do not exist for it. A `softmax` or an `amax` over `t`, or a sum over it, goes only over the others, whatever was computed for each cell before. `compile` does this for `until=`, in the text `<=`, and needs one operand there that has both axes, as the scores of an attention do. It stops at anything else that puts cells together along `t`, at a result that still has such cells, and at `same=`.

## Rules

A value never changes, so there is no `x += y`. `x = x + y` makes a new value and calls it `x`.

**Order in the text.** Everything goes from left to right, `+` and `-` last. `*[…]` and `*` in one line need parentheses, because it would be easy to read them wrongly.

**Axes.** A new axis such as `t` is also a type parameter of the function: `def attention[tok, hidden, t](…)`. It gets no size in `Model`. Its name can be that of an axis of the model, if both have the same size: `rename(y, hd, to=hidden)`.

**In a text,** an axis has one size in the whole file. If a value needs the same axis twice, rename one of them. In a file without `dim` lines sizes can be left out, for functions that you only want to look at: `moonlet show` then gives a warning. `moonlet compile` needs the size of every axis in the function that it places.

**An older way to write.** `·[…]`, `⊙` and `→` are `*[…]`, `*` and `->`. `moonlet show` prints them, and both can be read.

## Not in the list?

Many functions of PyTorch are a short formula of these. Write a function with it, which runs on every device: `def relu(x: {...}) -> {...}: return maximum(x, 0)`, and in the text `relu(x):` with the line `return maximum(x, 0)`.

| PyTorch | Formula, also in the text |
|---|---|
| `abs(x)` | `maximum(x, x * -1)` |
| `elu(x)` | `maximum(x, 0) + exp(minimum(x, 0)) - 1` |
| `gelu(x)` | `x * (erf(x * 0.7071067811865476) + 1) * 0.5` |
| `leaky_relu(x)` | `maximum(x, x * 0.01)` |
| `neg(x)` | `x * -1` |
| `relu(x)` | `maximum(x, 0)` |
| `rsqrt(x)` | `1 / sqrt(x)` |
| `sigmoid(x)` | `1 / (exp(x * -1) + 1)` |
| `softplus(x)` | `maximum(x, 0) + log(exp(minimum(x, x * -1)) + 1)` |
| `square(x)` | `x * x` |
| `tanh(x)` | `2 / (exp(x * -2) + 1) - 1` |

`exp(x) / (exp(x) + 1)` for `sigmoid` would be infinite divided by infinite for a large `x`. With `approximate="tanh"`, `gelu` has other values: `x * (1 / (exp((x + x * x * x * 0.044715) * -1.5957691216057308) + 1))`.

## A mean and a layer norm

The size of an axis is no number in Python, so it is a setting, here `n`:

```python
# x.mean(-1). n is the size of hidden
def mean[tok, hidden](x: {tok, hidden}, n: int) -> {tok}:
    return sum(x, over=hidden) / n


# F.layer_norm(x, (n,), w, b)
def layer_norm[tok, hidden](x: {tok, hidden}, w: {hidden}, b: {hidden}, n: int) -> {tok, hidden}:
    return rmsnorm(x - mean(x, n), over=hidden, eps=1e-5) * w + b
```

Is `Model(layer_norm, {"tok": 4, "hidden": 6}, n=6)` the same as in NumPy?

<!-- run: python crates/frontend/python/examples/layer_norm.py -->
```console
True
```

`var` and others are in [PyTorch and the same as a model](../../skills/pytorch-to-moonlet/operations.md), as text. For what is no formula there is [an operation of your own](own-operations.md).

Try it: `python crates/frontend/python/examples/layer_norm.py`, [the whole file](../../crates/frontend/python/examples/layer_norm.py)
