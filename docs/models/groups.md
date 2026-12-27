# Put weights in a group

Larger models have too many weights to list them in every function. A class based on `Params` gives a group of them a name. This is a whole file:

```python
from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.weights import Params


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    up: {hidden, ffn}
    down: {ffn, hidden}


def mlp[tok, hidden, ffn](x: {tok, hidden}, p: Mlp[hidden, ffn]) -> {tok, hidden}:
    h = silu(dot(x, p.gate, over=hidden)) * dot(x, p.up, over=hidden)
    return dot(h, p.down, over=ffn)


if __name__ == "__main__":
    print(build(mlp, {"tok": 8, "hidden": 4, "ffn": 16}).text, end="")
```

- **Axes** are type parameters, in the brackets after a name. They have no sizes here.
- **Shapes** are sets of axes: `{tok, hidden}`. `{hidden, ...}` takes any other axes as well, and `{...}` [any at all](layers.md#helper-functions). The order means something in one place: a result of the function that `build` gets [has its axes in that order](result-order.md), if no `...` stands there.
- **Weights** are a class based on `Params`.
- **`build`** gets the function, the size of each of its axes, and its settings.

It prints the model as text:

<!-- run: python crates/frontend/python/examples/mlp.py -->
```console
dim tok:8, hidden:4, ffn:16

params Mlp:
  gate : {hidden, ffn}
  up   : {hidden, ffn}
  down : {ffn, hidden}

mlp(x : {tok, hidden}, p : Mlp) -> {tok, hidden}:
  h = silu(x *[hidden] p.gate) * (x *[hidden] p.up)
  return h *[ffn] p.down
```

In the text, the class is `params`, and `dim` has the sizes for the whole file. Functions, names and [loops over layers](layers.md) are still there, because `build` reads your functions and never runs them.

`build(…)` gives a `Model`. It has the `text`, `save(path)`, and `check()`, which looks for mistakes that only show in the whole text and gives the warnings.

## In a plan

A plan has no groups. There, the weight `gate` in the group `p` is `p_gate`; to run it from Python, `p.gate` is right too. `flat()` shows the model with these names, one computation in each line. `print(build(mlp, …).flat())` gives:

<!-- run:
cd crates/frontend/python/examples && python -c "
from mlp import mlp
from moonlet.model import build
print(build(mlp, {'tok': 8, 'hidden': 4, 'ffn': 16}).flat(), end='')"
-->
```console
mlp(x : {tok:8, hidden:4} f32,
    p_gate : {hidden:4, ffn:16} f32,
    p_up : {hidden:4, ffn:16} f32,
    p_down : {ffn:16, hidden:4} f32):
  h_gate = x ·[hidden] p_gate
  h_silu = silu(h_gate)
  h_up = x ·[hidden] p_up
  h = h_silu ⊙ h_up
  mlp = h ·[ffn] p_down
  return mlp
```

The names of the values come from the text around them, so they stay when you add a line elsewhere.

Try it: `python crates/frontend/python/examples/mlp.py`, [the whole file](../../crates/frontend/python/examples/mlp.py)
