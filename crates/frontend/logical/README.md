# moonlet-logical

The model, before anyone thinks about devices: functions of tensors whose axes have names. This crate reads such a file, checks names and axes, and writes it out with one computation per line. [moonlet-compile](../../compiler/compile/README.md) divides it over devices, and [`moonlet run`](../../../docs/running.md) runs the result.

| What you want | Where |
|---|---|
| write a first model | [Five minutes](#five-minutes) |
| copy an attention layer | [Attention](#attention) |
| find how an operation is written | [Computations](#computations) |
| write `bf16`, or a mix of types | [Element types](#element-types) |
| repeat a layer | [Functions and layers](#functions-and-layers) |
| use an operation that is not here | [Operations of your own](#operations-of-your-own) |
| leave the number of tokens open | [Sizes that differ from run to run](#sizes-that-differ-from-run-to-run) |
| know what is not possible | [What it cannot do](#what-it-cannot-do) |
| write the text from a program | [Files written by a program](#files-written-by-a-program), or the package for [Python](../python/README.md) |

## Five minutes

A file has sizes (`dim`), groups of weights (`params`) and functions:

```console
$ cat examples/mlp.logical.moonlet
dim tok:8, hidden:4, ffn:16

params Mlp:
  gate, up : {hidden, ffn}
  down     : {ffn, hidden}

mlp(x : {tok, hidden}, p : Mlp):
  gate = silu(x *[hidden] p.gate)
  return (gate * (x *[hidden] p.up)) *[ffn] p.down
```

`moonlet show` checks it and prints one computation per line:

```console
$ moonlet show examples/mlp.logical.moonlet
mlp(x : {tok:8, hidden:4} f32,
    p_gate : {hidden:4, ffn:16} f32,
    p_up : {hidden:4, ffn:16} f32,
    p_down : {ffn:16, hidden:4} f32):
  gate_gate = x ·[hidden] p_gate
  gate = silu(gate_gate)
  up = x ·[hidden] p_up
  mul = gate ⊙ up
  mlp = mul ·[ffn] p_down
  return mlp
```

The names of the values come from the text around them, so they stay when you add a line elsewhere. `·[…]`, `⊙` and `→` are an older way to write `*[…]`, `*` and `->`, and can be read as well.

### Attention

```console
$ cat examples/attention.logical.moonlet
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

More examples: [Llama 3](examples/llama3-8b.logical.moonlet), with positions, layers and an MLP; [two kinds of layers](examples/mixed-layers.logical.moonlet); [the same function with another axis](examples/mlp-twice.logical.moonlet); [mixture of experts](examples/moe.logical.moonlet); [a cache](examples/decode.logical.moonlet).

### Computations

| Text | Meaning |
|---|---|
| `a *[hidden] b` | Multiplies and sums over `hidden`. This is the matrix product; several axes are possible. |
| `a * b`, `a / b`, `a + b`, `a - b` | For each cell. One side has to have all axes of the other. |
| `x * 0.5`, `x / sqrt(size(hd))`, `1 - x` | One side can be a [number](#numbers). |
| `maximum(a, b)`, `minimum(a, b)` | The larger and the smaller one, for each cell. One side has to have all axes of the other, or be a number: `maximum(x, 0)` is what is often called relu. |
| `outer(a, b)` | Each cell of `a` with each of `b`: `{tok}` and `{j}` give `{tok, j}`. Along an axis that both have, only matching cells: `{i, x}` and `{i, y}` give `{i, x, y}`. The axes of `a` come first. |
| `position(tok)` | The number of each entry of `tok`, from 0: a value `{tok}` of `i32`. If `tok` is divided, every device gets the numbers of its own entries. |
| `softmax(x, over=t)` | An operation. The others are `rmsnorm(x, over=…)`, which can also have `eps=1e-6` (without it, `eps` is 1e-5), `rotate_half(x, axis=…)`, which makes (−b, a) of the halves (a, b), `silu(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `cos(x)` and `sin(x)`, and those that [the file defines](#operations-of-your-own). |
| `sum(x, over=t)` | The cells along `t` added up. `t` is gone from the result. |
| `amax(x, over=t)` | The largest cell along `t`, which is gone from the result. If `t` is divided, its pieces are gathered first. |
| `v, i = topk(x, over=t, k=best:2)` | The two largest along `t`, the largest first, and their numbers along `t`, as `i32`. Both have the new axis `best` in the place of `t`. Of equal cells, the one with the lower number comes first. |
| `table[vocab=ids]` | For each number in `ids`, that entry of `vocab`. An axis that both have pairs, as in `a * b`: with `ids : {b, tok}`, each `b` reads its own part of a table `{b, vocab, hidden}`. |
| `cache[ctx=slot <- k]` | `cache` with the entries `slot` replaced by `k`. An axis that `cache` and `slot` both have pairs here too. |
| `x[layer=3]` | One entry, counted from 0. `x[layer=-1]` is the last one, and `-2` the one before it. The IR has the number from the start. Every second entry of `tok` is `y[r=0]` after `y = unflatten(x, tok -> j, r:2)`. |
| `convert(x, to=bf16)` | The same values, with another [element type](#element-types). |
| `rename(k, tok -> t)` | The same values, with another name for an axis. |
| `rename(k, tok -> t where t <= tok)` | The same, but each `tok` sees only the `t` up to itself. Also `t <= slot[tok]` and `same doc(tok, t)`, joined with `and`. |
| `unflatten(x, hidden -> head:4, hd)` | One axis becomes several, the first of which counts most: entry i of `hidden` is entry i / 2 of `head` and i % 2 of `hd`. One size can be left out. |
| `flatten(h, head, hd -> hidden)` | The other way round. The axes need not be neighbours; the new one stands where the first one stood. |
| `window(x, tok -> tok, k:4, before=3)` | For each `tok`, itself and the 3 before it, as the new axis `k`. [More below](#windows). |
| `a, b, c = cut(m, mix -> pre:4, post:4, comb)` | Neighbouring parts of an axis, from its beginning, each a value of its own. Together they are all of `mix`, so name also a part that nothing reads. One size can be left out. |
| `join(near, far, win, pick -> at)` | One value after the other along an axis, first the values and then the axis of each. Their other axes and element types are the same. `at` stands where `win` stood. |

#### Windows

`window(x, row -> out, a:3, stride=2, dilation=1, before=1, after=1)` gives a value with the axes `out` and `a` where `row` stood: entry `a` of window `out` is entry `out * 2 + a * 1 - 1` of `row`. The last four can be left out, and are then 1, 1, 0 and 0. What is done with a window is not a part of it:

```text
y = window(x, tok -> out, k:4) *[k, in] w  # convolution
y = sum(window(x, tok -> tok, k:4, before=3) * w, over=k)  # each channel by itself, and no token sees a later one
y = amax(window(x, row -> out, a:3, stride=2, before=1, after=1), over=a)  # max pooling
```

- **`before` and `after`** are entries that do not exist, before the first one and after the last one. As with a condition, a sum goes only over the others, and so do `amax` and `softmax`. So a sum treats them as 0 and `amax` as −∞.
- **The size of `out`** is computed if it is not known, and checked if it is. `out` can be `row` itself if there are as many windows as entries.
- **Two axes** need two windows, one in the other.
- **An axis with only an upper bound** can have windows that end at each entry, such as the first line of the table, and no others.

**What a condition does.** The cells that a `tok` does not see do not exist for it. A `softmax` or an `amax` over `t`, or a sum `*[t]`, goes only over the others, whatever was computed for each cell before. `moonlet compile` does this for `<=`, and needs one operand there that has both axes, as the scores of an attention do. It stops at anything else that puts cells together along `t`, at a result that still has such cells, and at `same`.

**Order.** Everything goes from left to right, `+` and `-` last. `*[…]` and `*` in one line need parentheses, because it would be easy to read them wrongly.

**Axes.** An axis has one size in the whole file. If a value needs the same axis twice, rename one of them. In a file without `dim` lines sizes can be left out, for functions that you only want to look at: `moonlet show` then gives a warning. `moonlet compile` needs the size of every axis in the function that it places.

### Numbers

A number is one that is written (`2`, `0.5`, `1e-5`, `inf`), the size of an axis (`size(hd)`), `sqrt(…)` of a number, or what `*`, `/`, `+` and `-` make of two of them. It stands next to a value and one of these four signs, or with a value in `maximum` and `minimum`.

- **It is computed when the file is read**, as an `f64`. The flat program has only the result: `x / sqrt(size(hd))` with `hd:4` is `x ⊙ 0.5`. So `x / 3` is `x` times the `f64` that is nearest to 1/3.
- **`size(hd)` is the whole size**, also if `hd` is divided over devices. An axis whose size is [known only when the program starts](#sizes-that-differ-from-run-to-run) has none.
- **A function of the file** that is called `size` or `sqrt` comes first. The same goes for `position` and the operations.
- **`inf` and `-inf`** can be added to a value, and stand in `maximum` and `minimum`: `minimum(x, -inf)` is −∞ everywhere, but for NaN. A value cannot be multiplied by them. Where a value is called `inf`, that name is the value.
- **Whole numbers** cannot be divided, be infinite, have a factor such as `0.5`, or a root. Convert them first.

### Element types

The element type says how the cells of a value are stored. It stands after the shape:

```text
params Net:
  embed : {vocab, hidden}
  mlp   : Mlp

net(ids : {tok} i32, p : Net bf16):
  x = mlp(p.embed[vocab=ids], p.mlp)
  y = rmsnorm(convert(x, to=f32), over=hidden)
  return convert(y, to=bf16)
```

- There are `f64`, `f32`, `f16`, `bf16`, `i64` and `i32`. A program in Rust can add others. If cells along an axis share a scale, the type names that axis: `nvfp4(hidden)`.
- `Net bf16` is for all weights in the group that do not say their own. With layers, write `Mlp bf16 over layer`.
- An input or weight that says nothing is `f32`.
- A function that is called takes what it is given, as `mlp` does here. If it says an element type, it must be given that one.
- **Nothing is converted by itself.** `a * b` needs the same type on both sides, and the result has it too. Only a type whose values cannot be added, such as `nvfp4`, can meet another one: the result has the other one.
- The numbers in `table[vocab=ids]` have to be whole numbers, such as `i32`.

### Operations of your own

An `op` line defines an operation. It says which shapes go in and come out, and not what is computed:

```text
op gelu x{*} -> {*}
op bottom_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

least(x : {tok:8, h:4}):
  v, i = bottom_k(gelu(x), over=h, k=low:2)
  return v
```

- It is the line of a system file ([SPEC 1.5](../../../SPEC.md#15-instructions-that-a-file-defines-provisional)), and `moonlet compile` writes it there too. In a model, `->` and `<=` can stand for `→` and `≤`. The blanks have to be as shown.
- The call follows from the line: the values in order, then axes and numbers by name, `k=low:2` for a new axis, and a name on the left for each result.
- `whole over` says that a device needs all of the axis. The compiler stops if it is divided.
- `linear x` says that `x` can be a partial sum. The compiler does not use this: it completes every sum before it is read. It is for system files that are written by hand.
- The line stands outside of functions, before or after them. Its name cannot be that of a function or of an instruction of the IR.
- To run the result, a device program must [compute the operation](../../../docs/extending.md#an-instruction).

### Sizes that differ from run to run

`dim tok: ..4096` gives only an upper bound, and the model is compiled once for all sizes up to it. The size is found in the inputs when the program starts. `moonlet run` uses only the memory that this size needs, and refuses larger inputs.

```text
dim tok: ..4096, hidden:64, vocab:1000

logits(x : {tok, hidden}, w : {hidden, vocab}):
  return softmax(x *[hidden] w, over=vocab)
```

Weights in `params` cannot have such an axis, because they are the same in every run. Neither can it be the axis of a `repeat`, be taken apart or put together with others, or be read at one entry.

### Functions and layers

A function can call others. Its inputs need no types if something in the file calls it. A name can be used again: `x = x + y` makes a new value, and the old one is out of reach.

```text
params Net:
  first  : Mlp
  layers : Mlp over layer

net(x : {tok, hidden}, p : Net):
  x = x + mlp(x, p.first)
  return repeat mlp over layer (x, p.layers)
```

`Mlp over layer` is one `Mlp` for each `layer`. `repeat` calls `mlp` once per layer: the first argument is what goes from layer to layer, and the others give each layer its part. More forms:

- `repeat f over layer[0..2] (x, p)`: only layers 0, 1 and 2. **The last number is included.**
- `x, y = repeat f over layer (x, y ; p)`: two values go from layer to layer.
- `x, all = repeat f over layer (x ; p)`: `f` returns one value more than goes to the next layer. `all` has these of all layers, with the axis `layer` in front. `all[layer=2]` is that of one layer.
- `mlp(x, p, ffn=wide)`: in this call, the axis `ffn` of `mlp` is `wide`. For its weights write `Mlp(ffn=wide)`.

The axis can also be that of the tokens, for a model that keeps a state. Each call gets the entry of its token, also of a value that is computed:

```text
step(S, k, v):
  S = S * 0.5 + k * v
  return S, silu(S)

f(k : {tok:8, h:4}, v : {tok, h}, S : {h}):
  last, all = repeat step over tok (S ; k * 2, v)
  return all * v
```

If the layers are all of an axis and one value goes through, they stay a function in the output. Otherwise they are written out one by one, and each line ends with its layer: `# layer=3`. A `repeat` in a function that is itself repeated is always written out. With `Options::loops`, which `moonlet compile --loops` sets, more layers stay a function: those that give several values, or read entries of a value that is computed. The output then has a line like `last, all = repeat step over tok (S ; k_mul, v)`.

#### The order of a result

A head can say what the function returns, and in which order the axes of the result are:

```text
conv(x : {n, in, row, col}, w : {out, in, a, b}) -> {n, out, row, col}:
```

- **Only the function that is placed gives its result this order.** For one that is called or repeated, the head says only which axes there are. Without a head, the order follows from the last operation.
- If the order is another one, the cells are moved at the end, in a copy. This needs no communication, whatever is divided.
- The cells of a type that cannot be added, such as `nvfp4`, cannot be moved: write `convert` first.

### Mistakes

All mistakes are reported at once, with the calls that led to them:

```console
$ moonlet show examples/mistakes.logical.moonlet
examples/mistakes.logical.moonlet:8:19: there is no axis hiden in the left side {tok, hidden}
  | gate = silu(x *[hiden] p.gate)
  |                 ^
  help: did you mean hidden?
  in mlp, called in line 13: y = mlp(x, p)
examples/mistakes.logical.moonlet:9:22: p has no weight upp. It has gate, up, down
  | up = x *[hidden] p.upp
  |                    ^
  help: did you mean up?
  in mlp, called in line 13: y = mlp(x, p)
examples/mistakes.logical.moonlet:14:7: softmax needs more: softmax(x, over=<axis>). The value is {tok, hidden}
  | z = softmax(x)
  |     ^
examples/mistakes.logical.moonlet:15:18: there is no value w
  | return y + z + w
  |                ^
```

The exit code is 0, or 1 if there are mistakes. `moonlet show --text <file>` prints the file in canonical form instead, with its comments. `moonlet check <file>` only looks for mistakes.

## What it cannot do

- **A number divided by a value**, as in `1 / x`, the logarithm of a number, and tables of numbers. A table that no formula makes has to be an input. Cosines of positions are `cos(outer(…))`.
- **Training.** There are no gradients, losses or optimizers.
- **Convolution without copies.** A `window` of 3 × 3 is 9 times as large as its value, and is written out. If the axis is divided, every device gets all windows, through an `all_reduce` of them.
- **Shapes from data**, conditions, loops other than `repeat`, and random numbers.
- **Reshaping in general.** `unflatten` and `flatten` always say which axis goes where. `cut` and `join` need the sizes when the model is compiled: an axis with only an upper bound cannot be cut or joined.
- **Other files.** A model is one file. Reuse is meant to happen in the program that writes it.
- Operations not in the table above. The list is [`src/syntax/ops.rs`](src/syntax/ops.rs).
- If layers are written out, an input can be divided along one axis, so not for each layer of three `repeat`s in each other.

## Files written by a program

A program can write text, one line for each step, or, in Rust, build a `File` and call `flatten`; all types are public.

- **Names** have only letters, digits and `_`, do not start with a digit, and are at most 128 characters. `layers.0.attn` is not possible. These words are taken: `and`, `convert`, `cut`, `dim`, `flatten`, `join`, `over`, `params`, `rename`, `repeat`, `return`, `same`, `shift`, `unflatten`, `where`.
- **Long formulas:** a line can have at most 96 operators and 32 brackets in brackets. Give the parts names. Expressions and calls together can be at most 250 deep, and calls 48.
- **Layers:** a loop in the program gives one call per layer. For one function for all layers, the program has to notice that they are equal, stack their weights (`Mlp over layer`) and write `repeat`.
- **Axes** need names. A program that knows only positions and sizes has to invent them, and has to see when an axis occurs twice in a value.
- **Weights** have to be declared, in `params` or as inputs of a function. A formula cannot create one. The order of the things in a file does not matter.
- **Problems** have a line and column in the generated text, so the program has to know which of its own lines wrote it.

## In Rust

```rust
use moonlet_logical::{flatten, File, Options};

let text = "f(x : {t:8, h:4}, w : {h}):\n  return silu(x) * w\n";
let file = File::parse(text).unwrap();
let (flat, _warnings) = flatten(&file, Options::default()).unwrap();
let f = &flat.functions[0];
assert_eq!(f.steps.len(), 2);
assert_eq!(f.steps[0].outputs[0].to_string(), "silu : {t:8, h:4} f32");
```

With `Options { unroll: true }` all layers are written out one by one.
