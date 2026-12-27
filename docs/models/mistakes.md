# Mistakes in a model

`Model` shows the mistakes at the lines of your Python file, all that can be found at once. This file has three mistakes:

```python
from moonlet.errors import ModelError
from moonlet.model import Model
from moonlet.ops import dot, silu, softmax
from moonlet.weights import Params


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    return dot(silu(x * p.gate), p.down, over=ffn)


def model[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]):
    y = mlp(x)
    z = softmax(x, over=hiden)
    return x + mlp(x, p)


try:
    Model(model, {"tok": 8, "hidden": 4, "ffn": 16})
except ModelError as e:
    print(str(e).strip())
```

It prints:

<!-- run: python crates/frontend/python/examples/mistakes.py -->
```console,wrap
crates/frontend/python/examples/mistakes.py:17:9: `mlp` needs more: `p`
  | y = mlp(x)
  |     ^^^^^^
  help: it is called as `mlp(x, p)`
crates/frontend/python/examples/mistakes.py:18:25: there is no axis `hiden` in `model`
  | z = softmax(x, over=hiden)
  |                     ^^^^^
  help: did you mean `hidden`?
crates/frontend/python/examples/mistakes.py:13:21: `tok` and `ffn` do not match in `*`
  | return dot(silu(x * p.gate), p.down, over=ffn)
  |                 ^^^^^^^^^^
  left    {tok, hidden}
           ^^^           not in the right side
  right   {hidden, ffn}
                   ^^^   not in the left side
  help: one side has to have all axes of the other
  help: to multiply matrices, write `dot(x, p.gate, over=hidden)`. To multiply without a sum, matching along `hidden`, write `outer(x, p.gate)`
  in mlp, called in crates/frontend/python/examples/mistakes.py:19: return x + mlp(x, p)
```

In the last one, two shapes do not fit. They stand below each other, under the line of your file: here `x` is the left side of `*`, and `p.gate` the right one. The `^^^` are only under the axes that are wrong, and `help` says what to write instead.

What `check()` and `compile` find is shown in the same way, for a topology or placement at its own lines, or at the entry of the dictionary. If the placement does not fit a computation, that is shown at the Python code too, and `divided in` names the lines or entries of the placement. The files in [`tests`](../../crates/frontend/python/tests) have many more, each with what is said under the line.

## Editors and type checkers

Python accepts a shape such as `{tok, hidden} @ i32` as an annotation, but type checkers do not know it as a type. These two lines at the top of a file turn that message off, and so does `invalid-type-form = "ignore"` under `[tool.ty.rules]` in `pyproject.toml`:

```text
# pyright: reportGeneralTypeIssues=false, reportInvalidTypeForm=false
# mypy: disable-error-code="valid-type, misc, syntax"
```

What is left works, as tried with pyright, mypy and ty: misspelled axes, weights that do not exist, and missing arguments such as `over=` are found while you type. Shapes are only checked by `Model`, and so are the arguments of [an operation of your own](own-operations.md), whose axes are not in its head. For a weight of the type `… | None`, checkers ask for a test against `None`, which a model function cannot have; add `# type: ignore` there.

## Mistakes in a text

`moonlet show` finds them in the text of a model, all at once, with the calls that led to them. For a text with four:

<!-- run:
cp -r crates/frontend/logical/examples models && cd models
moonlet show mistakes.logical.moonlet
-->
```console,wrap
mistakes.logical.moonlet:8:19: there is no axis `hiden` in the left side `{tok, hidden}`
  | gate = silu(x *[hiden] p.gate)
  |                 ^
  help: did you mean `hidden`?
  in mlp, called in line 13: y = mlp(x, p)
mistakes.logical.moonlet:9:22: `p` has no weight `upp`. It has `gate`, `up`, `down`
  | up = x *[hidden] p.upp
  |                    ^
  help: did you mean `up`?
  in mlp, called in line 13: y = mlp(x, p)
mistakes.logical.moonlet:14:7: `softmax` needs more: `softmax(x, over=<axis>)`
  | z = softmax(x)
  |     ^
  x   {tok, hidden}
mistakes.logical.moonlet:15:18: there is no value `w`
  | return y + z + w
  |                ^
```

The exit code is 0, or 1 if there are mistakes. `moonlet show --text <file>` prints the file in canonical form instead, with its comments. `moonlet check <file>` only looks for mistakes.

Try it: `python crates/frontend/python/examples/mistakes.py`, [the whole file](../../crates/frontend/python/examples/mistakes.py)
