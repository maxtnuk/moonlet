# PyTorch operations that are known

[`plan.follow`](answers.md) follows a run operation by operation. If the plan has the line on the left, the run can do it as on the right, and the answer can still be `matches`. An operation that is not here is computed with small random inputs, if that is possible. The answer is then `looks equal` or `different`, and otherwise [`unclear`](answers.md#after-looks-equal-or-unclear).

## Arithmetic

| In the plan | In the run |
|---|---|
| `matmul`, `add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `sqrt`, `silu`, `exp`, `log`, `erf`, `cos`, `sin`, `softmax`, `topk`, `convert` | the same, also `addmm`, and views and `cat` in between |
| `clamp_min`, `clamp_max` | `clamp` with one bound or both, `clamp_min`, `clamp_max`, and `relu` for `clamp_min` with `by=0`. Also with numbers around it: `F.relu(x + 0.5) - 0.5` is `clamp_min x by=-0.5`, and `-(-x).clamp(max=0.5)` too |
| `maximum`, `minimum` | also with the same numbers in both operands: `-torch.minimum(-x, -w)` |
| `sum` | `sum` along one dimension, also of a piece, which gives a part of the sum, along several in `f32` or `f64` if the plan has one `sum` after the other, and `torch.einsum("th->t", x)`. `mean` is a `sum` and a `scale` |
| `amax` | `amax` and `max` along one dimension that the rank has whole |
| `mul x, x`, `sqrt` | also `x ** 2`, `x.pow(2)`, `x.square()` and `x ** 0.5` |
| `scale`, `offset` | `x * 0.5`, `x / 2`, `x + 1`, `1 - x`. Two numbers are the same if they are so in the type of the cells: `1 / 3**0.5` and `3**-0.5` in `f32`. Steps in a row count as one: `-(x * 0.25)`, `x / 2 / -2` and `x * 0.75 - x` are `scale x by=-0.25`. The number can be in a tensor that is made while the `Recorder` is open: `x * torch.tensor(0.5)`. It can be anywhere in a product: `(q / 2) @ k`, and `q / 2**0.5` with `k / 2**0.5`, are `(q @ k) / 2`. In a sum both terms have it. Not in `f16`, where a product can be too large without it |
| `reciprocal`, and `exp x·0 / x` or other ones over x | `1 / x`, `x.reciprocal()`, `torch.rsqrt(x)` |
| the lines of a formula, such as `1 / (exp(-x) + 1)` | `sigmoid`, `tanh`, `softplus` in `f32`, `F.gelu(x)`, `F.gelu(x, approximate="tanh")`, `abs`, `x ** 3`, `F.leaky_relu` with a slope of at most 1, `F.layer_norm` over one dimension, `var` and `std`, `F.normalize`, `F.log_softmax`, and `torch.logsumexp` over one dimension. How they are written: [functions](../../skills/pytorch-to-moonlet/operations.md#functions-of-each-cell) and [norms](../../skills/pytorch-to-moonlet/operations.md#sums-norms-softmax). [`formulas.rs`](../../crates/compiler/follow/src/compute/formulas.rs) has the table. All but `abs` and `leaky_relu` in `f32` or `f64` only, since PyTorch rounds once to a smaller type. The two `gelu` are different functions |

## Shapes

| In the plan | In the run |
|---|---|
| the lines that `compile` adds if the head of a function says another order of the axes | `transpose`, `permute`: the cells are the same, and only their order has to be that of the result |
| `select` | `x[-1]`, `x[:, 3]`, `x.select`, and `x[-1:]` |
| `cut`, `join` | `split`, `x[2:]`, `narrow`, and `torch.cat` of the same values in the same order. `torch.stack`, if the plan gives each of them an axis of one cell with a product with ones |
| an axis that only one operand has | `expand`, `repeat`, `repeat_interleave`, such as for keys that several heads share |

## Layers

| In the plan | In the run |
|---|---|
| `rmsnorm` | `F.rms_norm`, `nn.RMSNorm`, or `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)`, also with `x * x`, `sqrt` and a division. The mean must be over one whole axis, the eps the same and under the root, and every step in `f32` or `f64` |
| `matmul`, `scale`, `softmax`, `matmul`, also with `causal_inf`, or an `add` of an input before the `softmax` | `F.scaled_dot_product_attention` in `f32` or `f64`, without dropout. An `attn_mask` of numbers can be an input. Seen on a CPU and on a GPU |
| a `matmul` for each of several weights, such as `q`, `k` and `v` | one weight, made with `torch.cat` while the `Recorder` is open, and its product cut where the weights were joined: `F.linear(x, qkv).split([16, 8, 8], -1)`. The weights can have different sizes. A bias, a `view` and other steps that do the same to every cell or row can be in between |
| `rotate_half` | `a, b = x.chunk(2, -1)` and `torch.cat([-b, a], -1)`, or `x[..., 0::2]`, `x[..., 1::2]` and `torch.stack([-b, a], -1).flatten(-2)` for an axis of 2. Also `x * cos - torch.cat([b, -a], -1) * sin`, and each half by itself: `torch.cat([a * cos - b * sin, b * cos + a * sin], -1)`. The axis can be a part of what the run cuts: `axis=r` after `unflatten hd→r:2,j`. A product of complex numbers turns neighbours: `torch.view_as_real(torch.view_as_complex(x) * torch.polar(ones, angle))` |
| `window(…)` of a model with a product and `sum` over its entries, or with `amax`, or a mean | `F.conv1d`, `F.conv2d`, `F.conv3d`, `F.max_pool1d` to `3d` and `F.avg_pool1d` to `3d`, also with `groups`, `stride`, `dilation`, `bias`, `padding` or an `F.pad` before it, and `[..., :-3]` after it. The axis that the windows go along must be whole. A `max_pool` with padding needs −∞ outside, as in the plan |

## Rows of a table

| In the plan | In the run |
|---|---|
| `lookup` | `F.embedding`, `table[ids]`, `index_select`, in a table that the rank has whole |
| `lookup` in a divided table | `no = (ids < lo) \| (ids >= hi)`, `(ids - lo).masked_fill(no, 0)`, `F.embedding`, and `.masked_fill(no[:, None], 0)`; also `index_select`, `torch.where(no[:, None], 0.0, rows)`, and `at = ids - lo` with `at < 0` and `at >= n`. Or with `own = (ids >= lo) & (ids < hi)`: `own * (ids - lo)`, `(ids - lo).clamp(0, n - 1)` or `.masked_fill(~own, 0)`, and then `rows * own[:, None]`. The start can be taken off for the own ids only, `own * (ids - lo * own)`, and `own` can have `\| more` for a range of more rows that is empty, as `(ids >= n) & (ids < n)`. The rows can also be multiplied or go through a `silu` before the zeros, if the plan does this with the tables. `at[no] = 0` is known from PyTorch 2.16 on; before, the recording does not have the number |
| `update`, which is `put` in Python | `cache.index_copy_(0, slot, k)` and `cache[slot] = k`, also `index_copy`, `index_put` and another dimension. The rank must have every place of the cache, and write all of `slot` and `k` at once |
| the first number of a `topk` | `argmax`, and the second result of `max` |
| `topk`, whose order nothing after it needs | also `x.topk(2, sorted=False)`, if the program uses the values and the numbers together and then adds them up over the chosen cells, multiplies matrices over them or writes each to its place with `scatter`. PyTorch does not promise an order, so an exchange or a result that can depend on it is `unclear` |
| `i32` | `int64` and `int32`: PyTorch has numbers of rows in `int64`, and the same numbers are the same rows. If they are made without an input also `int16`, `int8` and `uint8`, as long as they fit. For an input such a small type is at best `looks equal`, and `different` if one of its cells goes round, as 256 does in `uint8` |
| an input in `i32` or `i64` | also a mask in `bool`, as 0 and 1. `where`, `masked_fill`, `~`, `&`, `\|` and `==` do with it what PyTorch does with a `bool`. Only 0 and 1 are tried for it, so a formula of the plan that is right for these alone, such as `log(mask)`, is no difference |

## Numbers that the program makes

| In the plan | In the run |
|---|---|
| `position`, and what is computed from nothing else | numbers that the program makes without an input: `torch.arange`, `full`, `10000 ** -(k / 4)`, `cos`, `outer`, `cat`, `triu`, `clamp`, `minimum`, `where`, … |
| `causal_inf` | such numbers in `s + torch.full((n, n), -math.inf).triu(1)`, `s.masked_fill(hidden, -math.inf)`, `torch.where(seen, s, -math.inf)`, `is_causal=True` or an `attn_mask`. A mask can be put together with `&`, <code>&#124;</code>, `~`, `logical_and`, `logical_or`, `tril` and `triu`, and compared with `True` or `False`. It can depend on whole numbers of an input, as `torch.arange(n) > slot[:, None]`, or as `hidden[slot]` if `slot` also says rows of a cache or a table of the plan |

## Exchanges

An exchange of the plan can be the same one in the run, or [one of another kind](other-exchanges.md#an-exchange-of-another-kind) that gives every rank the same value.

| In the plan | In the run |
|---|---|
| `all_gather` of `y + b` | `all_gather(y) + b`, and the other way round. Also a factor, a bound, a `silu`, or another step that computes each gathered piece for itself, but not a `matmul`. A `softmax` can be one too, if it is not over the gathered axis. If the type changes in between, a note says how many bytes a rank gives. So does one if a rank needs [more or less of a bias](weights.md#a-rank-that-reads-a-whole-weight) for that |

These are in no plan, and are understood too:

- a [`broadcast`](broadcast.md) of what every rank that takes part has in the plan anyway
- a [`broadcast` or `scatter`](broadcast.md#each-rank-cuts-its-piece) of an input, of which each rank loads a piece in the plan
- reading a [whole input](weights.md#a-rank-that-reads-a-whole-weight), which the rank only cuts

## What to look out for

- **Windows are known only as in the table.** With `x.unfold`, with `x[:, at]` for a table of numbers `at`, or with `torch.cat([torch.zeros(…), x])` in front of `F.conv1d`, the answer is `unclear`. Write `F.pad` for the zeros.
- **Not understood** are a step of an `rmsnorm` that is used for something else, attention with another mask, and an entry that is taken after a product and not before it.
- **Some plans are refused.** [Which ones](../limits/pytorch.md#plans-that-are-refused).
- **Numbers that are made without an input** are not compared step by step. Both sides are computed, with how far rounding can put each cell off, and a tensor is a value of the plan if it has the same cells. More than 262,144 cells are not computed: the angles of 4096 tokens with 64 cells each fit, and a mask of 512 × 512. Of a table or a mask that the plan does not have, only the result says whether it is wrong.
- **Complex numbers** are read as pairs of real ones, for `view_as_complex`, `view_as_real`, `polar`, `complex`, the product and the sum of two complex tensors, and views. Others, such as `conj`, a quotient and a product with a real tensor, are not understood. An input can be complex too: it has one more axis in the plan, for the real and the imaginary part.
- **A table that is made before the `Recorder` is open**, such as `inv_freq` in a buffer, has no cells in the recording. [What to do](record.md#what-to-look-out-for). `cos[:n]` of a table that is an input is `lookup cos axis=pos` with `position axis=tok`.
- **A number in the text of the program** where the plan loads one is `unclear`, unless no number there gives the cells of the plan.
- **If a line of the plan has `by=inf` or `by=-inf`,** only the cells of the result and a missing exchange make a run `different`.
