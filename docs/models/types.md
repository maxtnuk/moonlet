# Choose element types

The element type says how the cells of a value are stored. In Python it stands after the shape, with an `@`:

```python
class Net[vocab, hidden](Params):
    embed: {vocab, hidden}
    scale: {hidden} @ f32


def net[tok, vocab, hidden](
    ids: {tok} @ i32,
    p: Net[vocab, hidden] @ bf16,
) -> {tok, hidden} @ bf16:
    x = take(p.embed, ids, over=vocab)
    y = rmsnorm(convert(x, to=f32), over=hidden) * p.scale
    return convert(y, to=bf16)
```

`bf16`, `f32` and `i32` are from `moonlet.dtypes`. In the text, `print(Model(net, …))`, there is no `@`:

<!-- run: python crates/frontend/python/examples/types_of_cells.py -->
```console
dim tok:8, vocab:100, hidden:16

params Net:
  embed : {vocab, hidden}
  scale : {hidden} f32

net(ids : {tok} i32, p : Net bf16) -> {tok, hidden} bf16:
  x = p.embed[vocab=ids]
  y = rmsnorm(convert(x, to=f32), over=hidden) * p.scale
  return convert(y, to=bf16)

```

- There are `f64`, `f32`, `f16`, `bf16`, `i64` and `i32`. A program in Rust can add others, and in Python `DType("nvfp4")` is such a type. If cells along an axis share a scale, the type names that axis: `nvfp4(hidden)`. `Model.check` and `Placement.compile` of the Python package know only the types in `moonlet.dtypes`.
- `Net[…] @ bf16`, in the text `Net bf16`, is for all weights in the group that do not say their own. With layers, the text has `Mlp bf16 over layer`.
- An input or weight that says nothing is `f32`, or what [`default_dtype`](#one-type-for-the-rest) says. `print(plan)` shows the type of each one: `ids: tok 8, i32`.
- A function that is called takes what it is given, whatever its type is. If it says an element type, it must be given that one.
- **Nothing is converted by itself.** `a * b` needs the same type on both sides, and the result has it too. Only a type whose values cannot be added, such as `nvfp4`, can meet another one: the result has the other one.
- The numbers in `table[vocab=ids]` have to be whole numbers, such as `i32`.

## One type for the rest

`default_dtype` is for the inputs and weights that say nothing, instead of `f32`. Here for the model of [Getting started](../getting-started.md):

```python
model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16}, default_dtype=bf16)
```

The text says it at each of them:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py .
python -c '
from small_mlp import *
from moonlet.dtypes import bf16
model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16}, default_dtype=bf16)
print(model, end="")'
-->
```console
dim tok:8, hidden:4, ffn:16

mlp(x : {tok, hidden} bf16, up : {hidden, ffn} bf16, down : {ffn, hidden} bf16) -> {tok, hidden}:
  wide = silu(x *[hidden] up)
  return wide *[ffn] down
```

- **A type that is written stays,** such as `ids: {tok} @ i32` or a group `@ f32`. So numbers of entries always need their `@ i32`.
- It can be `bf16`, `f16`, `f32` or `f64`. Values of two types still do not meet without `convert`.
- `dtype` is not the same: that is a [setting](layers.md#settings) of your function, if it has one.

Try it: `python crates/frontend/python/examples/types_of_cells.py`, [the whole file](../../crates/frontend/python/examples/types_of_cells.py)
