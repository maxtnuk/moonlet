# The text of a model

The text of a model has the same functions as the Python file, with signs in place of names such as `dot`. All `for` and `if` with settings are done, and each axis has its size:

```console
$ cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
$ python files.py && cd mlp
$ cat mlp.logical.moonlet
dim tok:8, hidden:4, ffn:16

mlp(x : {tok, hidden}, up : {hidden, ffn}, down : {ffn, hidden}) -> {tok, hidden}:
  wide = silu(x *[hidden] up)
  return wide *[ffn] down
```

- **`dim`** has the sizes, for the whole file.
- **The line of the function** has its inputs with their axes. `-> {tok, hidden}` is the order of the axes of the result, and can be left out.
- **Every other line** gives a name to a value, and `return` says what comes out.

A size can also stand at an axis: `mlp(x : {tok:8, hidden:4}, …)`.

## What a line can compute

| Text | Python | Meaning |
|---|---|---|
| `x *[hidden] up` | `dot(x, up, over=hidden)` | multiplies, and sums over `hidden` |
| `a + b`, `a * b` | the same | for each cell |
| `(x *[hidden] up) * 0.5 + b` | `dot(x, up, over=hidden) * 0.5 + b` | several in one line. `*[…]` and `*` need parentheses, and `+` does not |
| `softmax(x, over=tok)` | the same | along an axis |

[All operations](../models/operations.md) has the others, and [All operations in Python](../python/operations.md) how they are written there.

## Check it

`moonlet check` finds mistakes, such as an axis that is not there:

```console
$ moonlet check mlp.logical.moonlet | head -1
mlp.logical.moonlet: 0 mistakes, 0 warnings
```

`moonlet show` prints one computation in each line, with the names that the values have in a plan:

```console
$ moonlet show mlp.logical.moonlet
mlp(x : {tok:8, hidden:4} f32, up : {hidden:4, ffn:16} f32, down : {ffn:16, hidden:4} f32):
  wide_dot = x ·[hidden] up
  wide = silu(wide_dot)
  mlp = wide ·[ffn] down
  return mlp
```

A folder has one model. Groups of weights and other things that larger models need are under [Larger models](../advanced/models.md).
