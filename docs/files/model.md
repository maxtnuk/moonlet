# The text of a model

The text of a model has the same functions as the Python file, with signs in place of names such as `dot`. All `for` and `if` with settings are done, and each axis has its size. This is `print(model.text)` for the model of [Getting started](../getting-started.md):

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
python files.py && cd mlp
cat mlp.logical.moonlet
-->
```console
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

[All operations](../models/operations.md) has the others, each as in Python and as in the text.

## Check it

`moonlet check` finds mistakes, such as an axis that is not there. For this file it says:

<!-- run: moonlet check mlp.logical.moonlet | head -1 -->
```console
mlp.logical.moonlet: 0 mistakes, 0 warnings
```

`moonlet show` prints one computation in each line, with the names that the values have in a plan:

<!-- run: moonlet show mlp.logical.moonlet -->
```console
mlp(x : {tok:8, hidden:4} f32, up : {hidden:4, ffn:16} f32, down : {ffn:16, hidden:4} f32):
  wide_dot = x ·[hidden] up
  wide = silu(wide_dot)
  mlp = wide ·[ffn] down
  return mlp
```

A folder has one model. Groups of weights and other things that larger models need are under [Larger models](../advanced/models.md).

## Write it from a program

The package for [Python](../models/groups.md) writes the text for you. Another program can write it too, one line for each step, or, in Rust, build a `File` and call `flatten`; all types are public.

- **Names** have only letters, digits and `_`, do not start with a digit, and are at most 128 characters. `layers.0.attn` is not possible. These words are taken: `and`, `convert`, `cut`, `dim`, `flatten`, `join`, `over`, `params`, `rename`, `repeat`, `return`, `same`, `shift`, `unflatten`, `where`.
- **Long formulas:** a line can have at most 96 operators and 32 brackets in brackets. Give the parts names. Expressions and calls together can be at most 250 deep, and calls 48.
- **Layers:** a loop in the program gives one call per layer. For one function for all layers, the program has to notice that they are equal, stack their weights (`Mlp over layer`) and write `repeat`.
- **Axes** need names. A program that knows only positions and sizes has to invent them, and has to see when an axis occurs twice in a value.
- **Weights** have to be declared, in `params` or as inputs of a function. A formula cannot create one. The order of the things in a file does not matter.
- **Problems** have a line and column in the generated text, so the program has to know which of its own lines wrote it.
