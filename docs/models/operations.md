# All operations

| Text | Meaning |
|---|---|
| `a *[hidden] b` | Multiplies and sums over `hidden`. This is the matrix product; several axes are possible. |
| `a * b`, `a / b`, `a + b`, `a - b` | For each cell. One side has to have all axes of the other. |
| `x * 0.5`, `x / sqrt(size(hd))`, `1 - x` | One side can be a [number](numbers.md). |
| `maximum(a, b)`, `minimum(a, b)` | The larger and the smaller one, for each cell. One side has to have all axes of the other, or be a number: `maximum(x, 0)` is what is often called relu. |
| `outer(a, b)` | Each cell of `a` with each of `b`: `{tok}` and `{j}` give `{tok, j}`. Along an axis that both have, only matching cells: `{i, x}` and `{i, y}` give `{i, x, y}`. The axes of `a` come first. |
| `position(tok)` | The number of each entry of `tok`, from 0: a value `{tok}` of `i32`. If `tok` is divided, every device gets the numbers of its own entries. |
| `softmax(x, over=t)` | An operation. The others are `rmsnorm(x, over=…)`, which can also have `eps=1e-6` (without it, `eps` is 1e-5), `rotate_half(x, axis=…)`, which makes (−b, a) of the halves (a, b), `silu(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `cos(x)` and `sin(x)`, and those that [the file defines](own-operations.md). |
| `sum(x, over=t)` | The cells along `t` added up. `t` is gone from the result. |
| `amax(x, over=t)` | The largest cell along `t`, which is gone from the result. If `t` is divided, its pieces are gathered first. |
| `v, i = topk(x, over=t, k=best:2)` | The two largest along `t`, the largest first, and their numbers along `t`, as `i32`. Both have the new axis `best` in the place of `t`. Of equal cells, the one with the lower number comes first. |
| `table[vocab=ids]` | For each number in `ids`, that entry of `vocab`. An axis that both have pairs, as in `a * b`: with `ids : {b, tok}`, each `b` reads its own part of a table `{b, vocab, hidden}`. |
| `cache[ctx=slot <- k]` | `cache` with the entries `slot` replaced by `k`. An axis that `cache` and `slot` both have pairs here too. |
| `x[layer=3]` | One entry, counted from 0. `x[layer=-1]` is the last one, and `-2` the one before it. The plan has the number from the start. Every second entry of `tok` is `y[r=0]` after `y = unflatten(x, tok -> j, r:2)`. |
| `convert(x, to=bf16)` | The same values, with another [element type](types.md). |
| `rename(k, tok -> t)` | The same values, with another name for an axis. |
| `rename(k, tok -> t where t <= tok)` | The same, but each `tok` sees only the `t` up to itself. Also `t <= slot[tok]` and `same doc(tok, t)`, joined with `and`. |
| `unflatten(x, hidden -> head:4, hd)` | One axis becomes several, the first of which counts most: entry i of `hidden` is entry i / 2 of `head` and i % 2 of `hd`. One size can be left out. |
| `flatten(h, head, hd -> hidden)` | The other way round. The axes need not be neighbours; the new one stands where the first one stood. |
| `window(x, tok -> tok, k:4, before=3)` | For each `tok`, itself and the 3 before it, as the new axis `k`. [More](windows.md). |
| `a, b, c = cut(m, mix -> pre:4, post:4, comb)` | Neighbouring parts of an axis, from its beginning, each a value of its own. Together they are all of `mix`, so name also a part that nothing reads. One size can be left out. |
| `join(near, far, win, pick -> at)` | One value after the other along an axis, first the values and then the axis of each. Their other axes and element types are the same. `at` stands where `win` stood. |

**Order.** Everything goes from left to right, `+` and `-` last. `*[…]` and `*` in one line need parentheses, because it would be easy to read them wrongly.

**Axes.** An axis has one size in the whole file. If a value needs the same axis twice, rename one of them. In a file without `dim` lines sizes can be left out, for functions that you only want to look at: `moonlet show` then gives a warning. `moonlet compile` needs the size of every axis in the function that it places.

**An older way to write.** `·[…]`, `⊙` and `→` are `*[…]`, `*` and `->`. `moonlet show` prints them, and both can be read.

**Not in the list?** Many functions of PyTorch are a short formula of these, such as `gelu`, `layer_norm`, `sigmoid` and `var`: [PyTorch and the same as a model](../../skills/pytorch-to-moonlet/operations.md).
