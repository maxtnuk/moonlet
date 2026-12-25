# Models with groups of weights and layers

Write a model as Python functions over named axes, and get a [logical program](models.md): one text file with the whole model, before anyone thinks about devices. **Your functions are never run.** The package reads their source and evaluates it. Nothing is traced, so functions, names and loops over layers are still there in the text.

```bash
pip install ./crates/frontend/python   # in the folder of the repository
```

[Install Moonlet](install.md) says what it needs. The commands of these pages start in the folder of the repository. This is [`examples/mlp.py`](../crates/frontend/python/examples/mlp.py):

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
- **Shapes** are sets of axes: `{tok, hidden}`. `{hidden, ...}` takes any other axes as well, and `{...}` [any at all](models/layers.md#helper-functions). The order means something in one place: a result of the function that `build` gets [has its axes in that order](models/result-order.md), if no `...` stands there.
- **Weights** are a class based on `Params`.
- **`build`** gets the function, the size of each of its axes, and its settings.

```console
$ python crates/frontend/python/examples/mlp.py
dim tok:8, hidden:4, ffn:16

params Mlp:
  gate : {hidden, ffn}
  up   : {hidden, ffn}
  down : {ffn, hidden}

mlp(x : {tok, hidden}, p : Mlp) -> {tok, hidden}:
  h = silu(x *[hidden] p.gate) * (x *[hidden] p.up)
  return h *[ffn] p.down
```

`build(…)` gives a `Model`. It has the `text`, `save(path)`, and `check()`, which looks for mistakes that only show in the whole text and gives the warnings. `flat()` gives the program with one computation in each line.

A size that [differs from run to run](models/open-sizes.md) gets an upper bound: `build(mlp, {"tok": UpTo(4096), "hidden": 4, "ffn": 16})`, with `from moonlet.model import UpTo, build`. Weights and the number of layers need a number.

`compile(Placement(…))` gives a `Plan`, the same plan that `moonlet compile` writes. `print` shows [what each device has and does](plan.md#without-a-browser). It has the `text`, `save(path)`, `warnings`, [`gathers`](placements/gathering.md), `show("mlp.html")` for [a page](plan/page.md), and [`start`](python/run.md) to run it. If it computes something else than the model, which is a mistake of the compiler, `compile` raises `RuntimeError`. `compare=False` leaves [this comparison](commands/compile.md#the-result-is-compared-with-the-model) out.

## What a plan can say

| You want to know | Write | Read |
|---|---|---|
| whether a plan that was changed keeps the rules | `plan = Plan.of(Path("changed.system.moonlet"))` | [Check that a plan still computes the same](comparing.md) |
| whether it still computes what the model says | `plan.same(model)` | [Compare a plan with its model](comparing/model.md) |
| whether a run in PyTorch did what it says | `plan.follow("logs", inputs="inputs")` | [Check a PyTorch layer, step by step](pytorch.md) |
| how several plans differ | `show({"a": a, "b": b}, "both.html")` | [Compare placements](plan/compare.md#on-one-page) |
| what a run did, without a plan | `show("logs", "run.html")` | [Draw what your PyTorch code did](pytorch/page.md) |

`same` and `follow` give an `Answer`. `print` shows it, and it is true only if it is a proof: `assert plan.same(model)`. `Plan` and `Answer` are in `moonlet.model`, and `show` is in `moonlet.view`.

## Go on

| You want to | Read |
|---|---|
| find how an operation is written | [All operations](models/operations.md) |
| repeat a layer, or choose with a setting | [Repeat a layer](models/layers.md) |
| begin with a Transformer that is ready | [Layers that are ready](models/layers.md#layers-that-are-ready) |
| choose element types | [Choose element types](models/types.md) |
| use an operation that is not here | [Use an operation of your own](models/own-operations.md) |
| divide the model over devices | [Write a placement](placements.md) |
| try several placements | [Compare placements](plan/compare.md) |
| find out which placement is faster | [Find a fast placement in Python](python/estimate.md) |
| let a device compute while it communicates | [Compute in pieces, one after the other](placements/in-pieces.md) |
| run it, one token after the other | [Run a model for every token](python/run.md) |
| understand a message, or use a type checker | [Mistakes in a model](models/mistakes.md) |
| know what is refused, and why | [Limits of a model](models/limits.md) |
| check a program for `torch.distributed` | [Check a PyTorch layer, step by step](pytorch.md) |
