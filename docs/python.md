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
- **Shapes** are sets of axes: `{tok, hidden}`. `{hidden, ...}` takes any other axes as well, and `{...}` [any at all](models/layers.md#helper-functions). The order means something in one place: a result of the function that `build` gets [has its axes in that order](#the-order-of-the-axes-of-a-result), if no `...` stands there.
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

`compile(Placement(…))` gives a `Plan`, the same plan that `moonlet compile` writes. `print` shows [what each device has and does](plan.md#without-a-browser). It has the `text`, `save(path)`, `warnings`, [`gathers`](placements/gathering.md), `show("mlp.html")` for [a page](plan/page.md), and [`start`](python/run.md) to run it. If it computes something else than the model, which is a mistake of the compiler, `compile` raises `RuntimeError`. `compare=False` leaves [this comparison](commands/compile.md#the-result-is-compared-with-the-model) out.

## A size that is left open

`UpTo(4096)` gives only an upper bound, and the model is compiled once for all sizes up to it: `build(logits, {"tok": UpTo(4096), "hidden": 64, "vocab": 1000})`, with `from moonlet.model import UpTo, build`.

The size is found in the inputs when the program starts. A run uses only the memory that this size needs, and refuses larger inputs. In the text, the bound is `..4096`. This is [`open_size.py`](../crates/frontend/python/examples/open_size.py):

```console
$ python crates/frontend/python/examples/open_size.py
dim tok:..4096, hidden:64, vocab:1000

logits(x : {tok, hidden}, w : {hidden, vocab}) -> {tok, vocab}:
  return softmax(x *[hidden] w, over=vocab)
```

Weights in a group cannot have such an axis, because they are the same in every run. Neither can it be the axis of repeated layers, be taken apart or put together with others, or be read at one entry.

## The order of the axes of a result

The shape after `->` says what the function returns, and in which order the axes of the result are. In Python, `def conv[…](x: {n, into, row, col}, …) -> {n, row, col, out}:` gives this line of the text:

```text
conv(x : {n, into, row, col}, w : {out, into, a, b}) -> {n, row, col, out}:
```

- **Only the function that is placed gives its result this order.** For one that is called or repeated, it says only which axes there are. Without `->`, the order follows from the last operation.
- If the order is another one, the cells are moved at the end, in a copy. This needs no communication, whatever is divided.
- The cells of a type that cannot be added, such as `nvfp4`, cannot be moved: write `convert` first.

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
