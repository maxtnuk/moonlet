# All operations in Python

[In the text](../models/operations.md) of a model, the same operations have their own signs.

| Python | Meaning |
|---|---|
| `dot(a, b, over=hidden)` | Multiplies and sums over an axis, or over several: `over=(kv, hd)`. The matrix product. |
| `a * b`, `a / b`, `a + b`, `a - b` | For each cell. One side has to have all axes of the other. |
| `x * 0.5`, `x * cfg.hd**-0.5`, `1 - x`, `-x` | One side can be a number or a setting. `1 / x` is not possible yet, and `x * math.inf` is refused. |
| `outer(a, b)` | Each cell of `a` with each of `b`. Along an axis that both have, only matching cells: `{i, x}` and `{i, y}` give `{i, x, y}`. |
| `position(tok)` | The number of each entry of an axis, from 0, as whole numbers: `convert(position(tok), to=f32)`. The axis must exist already. |
| `maximum(a, b)`, `minimum(a, b)` | The larger and the smaller one, for each cell. One side has to have all axes of the other, or be a number: `maximum(x, 0)`, also `-math.inf`. |
| `sum(x, over=t)` | The cells along `t` added up. Import it: Python has another `sum`. |
| `amax(x, over=t)` | The largest cell along `t`. |
| `silu(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `cos(x)`, `sin(x)`, `softmax(x, over=t)`, `rmsnorm(x, over=hidden)`, `rotate_half(x, axis=hd)` | As their names say. `rmsnorm` can also have `eps=1e-6`, a number or a setting; without it, `eps` is 1e-5. |
| `sort(x, over=t)` | The cells along `t`, the smallest first and NaN last: `[2, 9, 5]` → `[2, 5, 9]`. For the largest first, write `-sort(-x, over=t)`. |
| `v, i = topk(x, over=expert, k=2, to=best)` | The two largest, and where they were, as whole numbers. Of equal cells, the first one comes first. `best` is a new axis. |
| `rename(k, tok, to=t)` | The same values, with another name for an axis. With `until=tok`, each `tok` sees only the `t` up to itself. Also `until=slot[tok]` and `same=doc`. |
| `unflatten(x, hidden, to=(head, hd), sizes=(4, ...))` | One axis becomes several, the first of which counts most. `...` is the size that follows from the others. |
| `flatten(h, (head, hd), to=hidden)` | The other way round: several axes become one. |
| `a, b = cut(m, mix, to=(pre, rest), sizes=(4, ...))` | Neighbouring parts of an axis, each a tensor. Together they are all of `mix`. `...` is what is left. |
| `join((near, far), (win, pick), to=at)` | One after the other along an axis, with the axis of each. Their other axes are the same. |
| `window(x, tok, to=(tok, k), size=4, before=3)` | For each `tok`, itself and the 3 before it, along the new axis `k`: what a convolution, pooling or a sliding attention reads. Also with `stride`, `dilation` and `after`. [Where there is nothing](../models/windows.md), a sum counts 0, and `amax` and `softmax` skip it. |
| `take(table, ids, over=vocab)` | For each number in `ids`, that entry of `vocab`. `ids` has whole numbers: `ids: {tok} @ i32`. |
| `take(y, 0, over=r)` | One entry of `r`, counted from 0; `-1` is the last one, also in the text of the model. After `y = unflatten(x, tok, to=(j, r), sizes=(..., 2))` it is every second entry of `tok`. |
| `put(cache, slot, k, over=ctx)` | `cache` with the entries `slot` replaced by `k`. |
| `convert(x, to=bf16)` | The same values, with another [element type](../models/types.md). |

`sort` is not a standard instruction, and neither is [an operation of your own](../models/own-operations.md). If a model calls one, `build` also writes [its `op` line](../models/own-operations.md), and a device program must [compute it](../extending/instruction.md).

A new axis such as `t` is also a type parameter of the function: `def attention[tok, hidden, t](…)`. It gets no size in `build`. The new name can also be that of an axis of the model, as in `rename(y, hd, to=hidden)`: both need the same size.

A value never changes, so there is no `x += y`. `x = x + y` makes a new value and calls it `x`.
