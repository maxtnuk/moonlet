# moonlet-follow

Says whether a run in PyTorch did what a system IR says. Every rank writes a log with [`moonlet.torch`](../../frontend/python/src/moonlet/torch): its operations, its collectives, and which tensors are the inputs and the result. This crate needs no PyTorch.

| What you want | Where |
|---|---|
| check your own program | [Checking your PyTorch code](../../../docs/pytorch.md) |
| the options, the names of inputs, the format of the log | [`moonlet follow`](../../../docs/commands/follow.md) |
| see whether an operation is known, and in which forms | [What is understood](#what-is-understood) |
| know what an answer proves | [The answers](#the-answers) |
| know why the answer is `unclear` | [When it stays unclear](#when-it-stays-unclear) |
| call it from Rust | [In Rust](#in-rust) |

## How a run is followed

- **How.** [`moonlet_same::Whole`](../same/README.md) writes every value of the system as an expression over the inputs. The logs are followed from the inputs, and each tensor becomes a piece of such an expression: which axes it has, which cells of them, and which part of a sum. An operation gives a value of the system only if the system has this operation on these values. Names and shapes are never used to guess.
- **Pieces.** A rank that does not say where its piece of an input begins is taken to have the one of the system, and `inputs` says which inputs these are. Their axes are found by their sizes. If two have the same number of cells, the answer is `unclear`. A `DTensor` says where its piece begins and which shape the whole has, so 4 × 4 cells of an 8 × 4 tensor are clear. Dimensions of one cell say nothing: a batch of one text, 1 × 9 × 16, can be `{tok:9, hidden:16}`. If a result has neighbouring axes of the system in one dimension, the answer can be `matches`, and says so. A rank can have all of an input that the system divides, and take its own piece later. That is at best `looks equal`, and `different` only if what it computes is.
- **Collectives** are paired as PyTorch pairs them: by group, and by their number within it. What the ranks then have is computed from what each of them sent, and compared with the line of the system.
- **Memory.** `dist.all_reduce` on gloo adds up the wrong cells, without an error, if the tensor has gaps in memory, or if its cells have another order than on the other ranks. The answer is then `unclear`. Whether NCCL does this is not known, and a run on it is treated in the same way. A log from before the line had `strides` does not say it.
- **Messages.** The first `send` from one rank to another belongs to the first `recv` there, and so on, within a group. NCCL does this too, and does not look at tags. If they are in another order than the messages, the answer is `unclear`, because gloo looks at them. What a rank gets is what was sent, so two that are exchanged are found where they are used. A message that the system does not have is not `different` for that: a program can send a value in two parts. Then `matches` is not said.
- **Devices with other values.** A value `@chip:0` is an input or a result of rank 0 only. If another rank names it as an input too, the answer is not `matches`.

### Padding

Of `tok:5▹6/chip`, the ranks have 3 and 2 cells, or 3 and 3 with zeros at the end. An input can be such a piece too, if the system pads it right after the `load`. Such a piece is known as some rows of the whole value, and what is done to every row alike is followed as for any other tensor.

- **Is it 0?** Of the padding it is known whether it is 0. A gather does not need that if the padding is cut off later. A sum over the rows does, and so does a matrix product over them, in both operands: after `exp` a program has to set it to 0 again, with `masked_fill`.
- **What is communicated** can have the padding or not: 2 rows that the chips of a node add up, or whose columns they gather, are the 3 of the system, if all of them have the same rows.
- **Angles and masks.** A rank can make the angles and the causal mask of its own tokens only, and these are found by their numbers.
- **Keys and values** can be gathered and keep their padding, if the mask hides it from every query and it is 0 in the values.
- **A result** can have the padding or not; if it does, the padded cells must be 0.
- **Anything else,** such as rows that are written into a larger tensor and added up, is computed [cell by cell](#cell-by-cell), and is at best `looks equal`.

## What is understood

Of the operations that PyTorch does:

| In the system | In the run |
|---|---|
| `matmul`, `add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `sqrt`, `silu`, `exp`, `log`, `cos`, `sin`, `softmax`, `topk`, `convert` | the same, also `addmm`, and views and `cat` in between |
| `clamp_min`, `clamp_max` | `clamp` with one bound or both, `clamp_min`, `clamp_max`, and `relu` for `clamp_min` with `by=0`. Also with numbers around it: `F.relu(x + 0.5) - 0.5` is `clamp_min x by=-0.5`, and `-(-x).clamp(max=0.5)` too |
| `i32` | `int64` and `int32`: PyTorch has numbers of rows in `int64`, and the same numbers are the same rows. If they are made without an input also `int16`, `int8` and `uint8`, as long as they fit. For an input such a small type is at best `looks equal`, and `different` if one of its cells goes round, as 256 does in `uint8` |
| `maximum`, `minimum` | also with the same numbers in both operands: `-torch.minimum(-x, -w)` |
| `sum` | `sum` along one dimension, also of a piece, which gives a part of the sum, along several in `f32` or `f64` if the system has one `sum` after the other, and `torch.einsum("th->t", x)`. `mean` is a `sum` and a `scale` |
| `amax` | `amax` and `max` along one dimension that the rank has whole |
| `window(…)` of a model with a product and `sum` over its entries, or with `amax`, or a mean | `F.conv1d`, `F.conv2d`, `F.conv3d`, `F.max_pool1d` to `3d` and `F.avg_pool1d` to `3d`, also with `groups`, `stride`, `dilation`, `bias`, `padding` or an `F.pad` before it, and `[..., :-3]` after it. The axis that the windows go along must be whole. A `max_pool` with padding needs −∞ outside, as in the system |
| the first number of a `topk` | `argmax`, and the second result of `max` |
| `mul x, x`, `sqrt` | also `x ** 2`, `x.pow(2)`, `x.square()` and `x ** 0.5` |
| `lookup` | `F.embedding`, `table[ids]`, `index_select`, in a table that the rank has whole |
| the lines that `compile` adds if the head of a function says another order of the axes | `transpose`, `permute`: the cells are the same, and only their order has to be that of the result |
| `scale`, `offset` | `x * 0.5`, `x / 2`, `x + 1`, `1 - x`. Two numbers are the same if they are so in the type of the cells: `1 / 3**0.5` and `3**-0.5` in `f32`. Steps in a row count as one: `-(x * 0.25)`, `x / 2 / -2` and `x * 0.75 - x` are `scale x by=-0.25`. The number can be in a tensor that is made while the log is open: `x * torch.tensor(0.5)`. It can be anywhere in a product: `(q / 2) @ k`, and `q / 2**0.5` with `k / 2**0.5`, are `(q @ k) / 2`. In a sum both terms have it. Not in `f16`, where a product can be too large without it |
| `select` | `x[-1]`, `x[:, 3]`, `x.select`, and `x[-1:]` |
| `cut`, `join` | `split`, `x[2:]`, `narrow`, and `torch.cat` of the same values in the same order. `torch.stack`, if the system gives each of them an axis of one cell with a product with ones |
| `lookup` in a divided table | `no = (ids < lo) \| (ids >= hi)`, `(ids - lo).masked_fill(no, 0)`, `F.embedding`, and `.masked_fill(no[:, None], 0)`; also `index_select`, `torch.where(no[:, None], 0.0, rows)`, and `at = ids - lo` with `at < 0` and `at >= n`. The rows can also be multiplied or go through a `silu` before the zeros, if the system does this with the tables. `at[no] = 0` is known from PyTorch 2.16 on; before, the log does not have the number |
| `rmsnorm` | `F.rms_norm`, `nn.RMSNorm`, or `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)`, also with `x * x`, `sqrt` and a division. The mean must be over one whole axis, the eps the same and under the root, and every step in `f32` or `f64` |
| `exp x·0 / x`, or other ones over x | `1 / x`, `x.reciprocal()`, `torch.rsqrt(x)` |
| the lines of a formula, such as `1 / (exp(-x) + 1)` | `sigmoid`, `tanh`, `softplus` in `f32`, `F.gelu(x, approximate="tanh")`, `abs`, `x ** 3`, `F.leaky_relu` with a slope of at most 1, `F.layer_norm` over one dimension, `var` and `std`, `F.normalize`, and `F.log_softmax`. [`formulas.rs`](src/compute/formulas.rs) has the table. All but `abs` and `leaky_relu` in `f32` or `f64` only, since PyTorch rounds once to a smaller type. The exact `gelu` is another function |
| an axis that only one operand has | `expand`, `repeat`, `repeat_interleave`, such as for keys that several heads share |
| `matmul`, `scale`, `softmax`, `matmul`, also with `causal_inf`, or an `add` of an input before the `softmax` | `F.scaled_dot_product_attention` in `f32` or `f64`, without dropout. An `attn_mask` of numbers can be an input. Seen on a CPU only |
| `rotate_half` | `a, b = x.chunk(2, -1)` and `torch.cat([-b, a], -1)`, or `x[..., 0::2]`, `x[..., 1::2]` and `torch.stack([-b, a], -1).flatten(-2)` for an axis of 2. Also `x * cos - torch.cat([b, -a], -1) * sin`, and each half by itself: `torch.cat([a * cos - b * sin, b * cos + a * sin], -1)`. The axis can be a part of what the run cuts: `axis=r` after `unflatten hd→r:2,j`. A product of complex numbers turns neighbours: `torch.view_as_real(torch.view_as_complex(x) * torch.polar(ones, angle))` |
| `position`, and what is computed from nothing else | numbers that the program makes without an input: `torch.arange`, `full`, `10000 ** -(k / 4)`, `cos`, `outer`, `cat`, `triu`, `clamp`, `minimum`, `where`, … |
| `causal_inf` | such numbers in `s + torch.full((n, n), -math.inf).triu(1)`, `s.masked_fill(hidden, -math.inf)`, `torch.where(seen, s, -math.inf)`, `is_causal=True` or an `attn_mask`. A mask can be put together with `&`, <code>&#124;</code>, `~`, `logical_and`, `logical_or`, `tril` and `triu`, and compared with `True` or `False` |

- **Windows are known only as in the table.** With `x.unfold`, with `x[:, at]` for a table of numbers `at`, or with `torch.cat([torch.zeros(…), x])` in front of `F.conv1d`, the answer is `unclear`. Write `F.pad` for the zeros.
- **Not understood** are a step of an `rmsnorm` that is used for something else, attention with another mask, and an entry that is taken after a product and not before it.
- **Of the system** are refused: sizes that are known only later, and other communication than `all_reduce`, `switch_reduce`, `all_gather` and `send` of whole values.
- **Numbers that are made without an input** are not compared step by step. Both sides are computed, with how far rounding can put each cell off, and a tensor is a value of the system if it has the same cells. More than 262,144 cells are not computed: the angles of 4096 tokens with 64 cells each fit, and a mask of 512 × 512. Of a table or a mask that the system does not have, only the result says whether it is wrong.
- **Complex numbers** are read as pairs of real ones, for `view_as_complex`, `view_as_real`, `polar`, `complex`, the product and the sum of two complex tensors, and views. Others, such as `conj`, a quotient and a product with a real tensor, are not understood. An input can be complex too: it has one more axis in the system, for the real and the imaginary part.
- **A table that is made before the log begins**, such as `inv_freq` in a buffer, has no cells in the log. Either it is an input of the system, `freq : {j}`, or the program makes it once more while the log is open: `model.rotary.inv_freq = make_inv_freq()` in the `with Log(…)`. `cos[:n]` of a table that is an input is `lookup cos axis=pos` with `position axis=tok`.
- **A number in the text of the program** where the system loads one is `unclear`, unless no number there gives the cells of the system.
- **If a line of the system has `by=inf` or `by=-inf`,** only the cells of the result and a missing exchange make a run `different`.

## The answers

- **`Matches`** means that every rank computed its result as the system says, with the same communication and no other. An exchange can be [of another kind](#an-exchange-of-another-kind); a note says so.
- **`MatchesIf`** is the same on conditions, which it has as text: that a function of the program computes what an instruction of the system does. The program names it with `ops=`. The inside of such a function is not compared, but it may not read, write or send anything besides its arguments. What goes in has to be what a line of the system reads, with all cells of the axes that the instruction needs whole.
- **`Different`** needs evidence: a cell of a result that differs, another shape, an exchange that the system does not have or that is left out, or a number that nothing later can make up for. That the system has no such operation is none, because every formula can be written in other ways: `x[:, 0] * w[0] + x[:, 1] * w[1]` is `x @ w`.
- **`LooksEqual`** means that something is not understood, or not done as in the system, and every result has the cells of the system for seven sets of random inputs. That is no proof: it misses an eps of 1e-12 that the run leaves out, and another bound that is reached for rare inputs only.
- **`Unclear`** is the answer whenever something is not understood, or the system has no such operation, and the result cannot be computed either. The operation is named.

**Not seen:** cells of an input that were wrong before the log began, which `moonlet follow --inputs` compares with the help of `inputs`; kernels that compute something else than they should; and what the [log itself](../../../docs/pytorch/log.md) does not have.

### An exchange of another kind

A run can do one exchange of the system with one of another kind that gives every rank the same value. That is `matches`, with a note:

```text
all_gather and a sum for nvswitch:ar1, which is an all_reduce in the system. A rank gives 192 bytes and gets 384, and in the system it gives 192 and gets 192
```

| In the system | In the run |
|---|---|
| `all_reduce` | `all_gather` of the parts, and a sum of all of them: `sum(parts)`, `parts[0] + parts[1]`, `torch.stack(parts).sum(0)`, `out.view(n, …).sum(0)`, in any order |
| `all_gather` | `all_reduce` of the pieces, each where it belongs among zeros: `a = torch.zeros(…); a[4:8] = x`, `F.pad`, `torch.cat` with zeros |

- **The same ranks and pieces, and one call for one line.** With another group, a part that is added twice or left out, a piece in the place of another one, or one rank that does it differently, the answer is what it was: `different`, or not `matches`.
- **Every rank has to add up the parts.** Until then nothing else is known of them. If they go into an operation or an exchange that is not in this table, such as `parts.roll(1, 0)`, the cells of the result are computed, and the answer is `looks equal`, `different` or `unclear`. If a rank does nothing with them, the gather is one that the system does not have.
- **Not for** a gather over more ranks than the line has, messages, pieces of an axis that is padded, and a sum of some parts that is joined with other sums.

### Wrong numbers

A wrong number is a mistake for sure only where nothing can change it any more: in a `softmax`, in an exchange, or in the result. Before a product nothing is said yet, because a factor can still come after it. So a tensor that is no value of the system is still followed. Every input gets a few random numbers, and both sides are computed with them.

- **It is `different`** where a `softmax`, a `silu` or the result reads other numbers than anywhere in the system, because no other way to write the formula makes the run right then.
- **For a `softmax`** that holds only if nothing but products with other tensors read it, as in attention: its squares, divided by their sum, are the `softmax` of twice as much. In the same way `exp(x / 2) ** 2` is `exp(x)`, so for `exp`, `log`, `sqrt`, `cos` and `sin` only the cells of the result tell.
- **A result that is another value of the system** with the same numbers, such as one with a bound that the system has twice, is not `different`.
- **Equal numbers prove nothing:** `x @ (m ⊙ w).T` for `(x ⊙ w) @ m.T` does not become `matches`.
- **What these numbers do not show:** which cells a mask hides, the order of cells, and angles that only differ in where they are used. Where the system has a `sum`, an `amax` or a `topk`, or takes the root of a number that is negative here, they say nothing for sure of what is computed with it.

### Cell by cell

If the result is still unknown after all this, it is computed cell by cell, over all ranks: from the last tensors that are values of the system, through operations that are not understood and through the exchanges after them. The system is computed with the same inputs. A cell that differs by more than rounding explains is `different`, such as `cell [0, 3] of y is 0.25, and 0.5 in the system, for random inputs`. If all cells of all results are equal, the answer is `looks equal`. This also holds if a value on the way was another one, and a later step made up for it. It says nothing of the communication.

- **Seven times:** with ordinary numbers; with some between 0 and 1; once with numbers near 0.001 and once with numbers near 1000, which show an eps and a bound; twice with some inputs large and others small, which shows a `maximum x, w` that the run leaves out; and with negative numbers, since the largest of many cells is seldom negative by chance. If the tensors are small, all this is done eight times.
- **Numbers of rows** are first the last row, the first one, and those on both sides of a `clamp_max` or a `clamp_min` of the system, and then all others, as far as the input has cells. So `ids.clamp(max=2)` for `max=3` is `different`.
- **A write to a part,** such as `out[2:4] += x`, changes the whole tensor and its other views too, if the log has the operations that made them from one another. An input is taken to have a cell of its own in every place.
- **What it misses** is a difference that these inputs do not show: a very small eps, a bound beyond some thousands, a scale that is negative (inputs without axes are positive here), and in a large table a wrong row that no token of these inputs asks for.

### When it stays unclear

Also after the computation cell by cell, the answer stays `unclear`

- if no cell differs, but a result cannot be computed with one of the sets, other than the negative one, such as the root of an input that can be negative, or if rounding could hide more than a thousandth of the largest cell, as in `bf16`;
- after more than 16,777,216 cells and products in all, or for a tensor of more than 262,144 cells;
- if the program reads a number that comes from an input, such as with `x.max().item()`. With other inputs it would have been another one;
- if an input that is not whole numbers is compared with something, since it may be a mask, or if the run does not have an input of the system;
- if the run did not finish, or its result has another type (`int64` for `i32` is none), or as many cells in a shape that cuts an axis or has them in another order. With another number of cells it is `different`;
- if two cells that a `topk` or a `max` chooses from are too close, or a number is larger or smaller than its type has.

## In Rust

```rust
use moonlet_follow::{follow, Answer};

let system = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8/chip} f32
  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {tok:8} f32 ^  after(chip:ld1)
  return y
";
let system = moonlet::System::parse("f", system).unwrap();
let log = |rank: usize, order: &str| {
    let text = format!("\
moonlet log 1
rank {rank} of 2
input x %0:float32[4]&0 at [{}]
begin 0 c10d::allgather_(output_tensors=[[%1:float32[4]&1, %2:float32[4]&2]], input_tensors=[%0]) group 0 [0,1] @ f.py:3
waited 0
aten::cat(tensors=[{order}], dim=0) -> %3:float32[8]&3 @ f.py:4
result %3 @ f.py:5
finished
", 4 * rank);
    (format!("rank{rank}.log"), text)
};
let known = moonlet::ops::known();

let right = [log(0, "%1, %2"), log(1, "%1, %2")];
assert_eq!(follow(&system, &right, &known).unwrap(), Answer::Matches(vec![]));

let wrong = [log(0, "%1, %2"), log(1, "%2, %1")];
let Answer::Different(found) = follow(&system, &wrong, &known).unwrap() else { panic!() };
assert_eq!(found[0].to_string(), "rank 1, f.py:5: the result is not y: the pieces of x are joined in the order [1, 0] (f.py:4)");
```

## Tests

[`tests/runs.txt`](tests/runs.txt) has the logs of small programs, right and wrong ones, from [`torch_runs.py`](../../frontend/python/tests/torch_runs.py). So these tests need no PyTorch. After a change of that file, or of what is logged:

```bash
python crates/frontend/python/tests/torch_runs.py crates/compiler/follow/tests/runs.txt
```
