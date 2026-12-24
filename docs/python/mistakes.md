# Mistakes and type checkers in Python

They are shown at the Python code, all that can be found at once. This is [`examples/mistakes.py`](../../crates/frontend/python/examples/mistakes.py):

```python
from moonlet.errors import ModelError
from moonlet.model import build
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
    build(model, {"tok": 8, "hidden": 4, "ffn": 16})
except ModelError as e:
    print(str(e).strip())
```

```console
$ python crates/frontend/python/examples/mistakes.py
crates/frontend/python/examples/mistakes.py:17:9: mlp needs more: p
  | y = mlp(x)
  |     ^^^^^^
  help: it is called as mlp(x, p)
crates/frontend/python/examples/mistakes.py:18:25: there is no axis hiden in model
  | z = softmax(x, over=hiden)
  |                     ^^^^^
  help: did you mean hidden?
crates/frontend/python/examples/mistakes.py:13:21: * needs one side to have all axes of the other. Left is {tok, hidden}, right is {hidden, ffn}
  | return dot(silu(x * p.gate), p.down, over=ffn)
  |                 ^^^^^^^^^^
  help: to multiply matrices, write dot(x, p.gate, over=hidden). To multiply without a sum, matching along hidden, write outer(x, p.gate)
  in mlp, called in crates/frontend/python/examples/mistakes.py:19: return x + mlp(x, p)
```

What `check()` and `compile` find is shown in the same way, for a topology or placement at its own lines, or at the entry of the dictionary. If the placement does not fit a computation, that is shown at the Python code too, and `divided in` names the lines or entries of the placement. The files in [`tests`](../../crates/frontend/python/tests) have many more, each with what is said under the line.

## Editors and type checkers

Python accepts a set as an annotation, but type checkers do not know it as a type. These two lines at the top of a file turn that message off, and so does `invalid-type-form = "ignore"` under `[tool.ty.rules]` in `pyproject.toml`:

```python
# pyright: reportGeneralTypeIssues=false
# mypy: disable-error-code="valid-type, misc"
```

What is left works, as tried with pyright, mypy and ty: misspelled axes, weights that do not exist, and missing arguments such as `over=` are found while you type. Shapes are only checked by `build`. For a weight of the type `… | None`, checkers ask for a test against `None`, which a model function cannot have; add `# type: ignore` there.
