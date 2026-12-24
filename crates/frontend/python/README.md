# moonlet for Python

Write a model as Python functions over named axes, and get a [logical program](../logical/README.md): one text file with the whole model, before anyone thinks about devices. **Your functions are never run.** The package reads their source and evaluates it. Nothing is traced, so functions, names and loops over layers are still there in the text.

| What you want | Where |
|---|---|
| write a model | [Five minutes](#five-minutes), then [Computations](#computations) |
| repeat a layer, or choose with a setting | [Functions and layers](#functions-and-layers), [Settings](#settings) |
| begin with a Transformer that is ready | [Layers that are ready](#layers-that-are-ready) |
| divide the model over devices | [Compiling for several devices](#compiling-for-several-devices) |
| run it, one token after the other | [Running it for every token](#running-it-for-every-token) |
| check a program for `torch.distributed` | [Checking your PyTorch code](../../../docs/pytorch.md); its log is written by [`moonlet.torch`](#logs-of-a-pytorch-program) |
| know what is refused, and why | [What it cannot do](#what-it-cannot-do), [What to know](#what-to-know) |

It needs Python 3.14 or newer. The checker inside is written in Rust, so installing from source also needs [Rust](https://rustup.rs) 1.100 or newer.

## Five minutes

Install it from this folder with `pip install .`. This is [`examples/mlp.py`](examples/mlp.py):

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
- **Shapes** are sets of axes: `{tok, hidden}`. `{hidden, ...}` takes any other axes as well. The order means something in one place: a result of the function that `build` gets [has its axes in that order](../logical/README.md#the-order-of-a-result), if no `...` stands there.
- **Weights** are a class based on `Params`.
- **`build`** gets the function, the size of each of its axes, and its settings.

```console
$ python examples/mlp.py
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

A size that [differs from run to run](../logical/README.md#sizes-that-differ-from-run-to-run) gets an upper bound: `build(mlp, {"tok": UpTo(4096), "hidden": 4, "ffn": 16})`, with `from moonlet.model import UpTo, build`. Weights and the number of layers need a number.

### Computations

| Python | Meaning |
|---|---|
| `dot(a, b, over=hidden)` | Multiplies and sums over an axis, or over several: `over=(kv, hd)`. The matrix product. |
| `a * b`, `a / b`, `a + b`, `a - b` | For each cell. One side has to have all axes of the other. |
| `x * 0.5`, `x * cfg.hd**-0.5`, `1 - x`, `-x` | One side can be a number or a setting. `1 / x` is not possible yet, and `x * math.inf` is refused. |
| `outer(a, b)` | Each cell of `a` with each of `b`. Along an axis that both have, only matching cells: `{i, x}` and `{i, y}` give `{i, x, y}`. |
| `position(tok)` | The number of each entry of an axis, from 0, as whole numbers: `convert(position(tok), to=f32)`. The axis must exist already. |
| `maximum(a, b)`, `minimum(a, b)` | The larger and the smaller one, for each cell. One side has to have all axes of the other, or be a number: `maximum(x, 0)`, also `-math.inf`. |
| `sum(x, over=t)` | The cells along `t` added up. Import it: Python has another `sum`. |
| `amax(x, over=t)` | The largest cell along `t`. |
| `silu(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `cos(x)`, `sin(x)`, `softmax(x, over=t)`, `rmsnorm(x, over=hidden)`, `rotate_half(x, axis=hd)`, `sort(x, over=t)` | As their names say. `rmsnorm` can also have `eps=1e-6`, a number or a setting; without it, `eps` is 1e-5. |
| `v, i = topk(x, over=expert, k=2, to=best)` | The two largest, and where they were, as whole numbers. Of equal cells, the first one comes first. `best` is a new axis. |
| `rename(k, tok, to=t)` | The same values, with another name for an axis. With `until=tok`, each `tok` sees only the `t` up to itself. Also `until=slot[tok]` and `same=doc`. |
| `unflatten(x, hidden, to=(head, hd), sizes=(4, ...))` | One axis becomes several, the first of which counts most. `...` is the size that follows from the others. |
| `flatten(h, (head, hd), to=hidden)` | The other way round: several axes become one. |
| `a, b = cut(m, mix, to=(pre, rest), sizes=(4, ...))` | Neighbouring parts of an axis, each a tensor. Together they are all of `mix`. `...` is what is left. |
| `join((near, far), (win, pick), to=at)` | One after the other along an axis, with the axis of each. Their other axes are the same. |
| `window(x, tok, to=(tok, k), size=4, before=3)` | For each `tok`, itself and the 3 before it, along the new axis `k`: what a convolution, pooling or a sliding attention reads. Also with `stride`, `dilation` and `after`. [Where there is nothing](../logical/README.md#windows), a sum counts 0, and `amax` and `softmax` skip it. |
| `take(table, ids, over=vocab)` | For each number in `ids`, that entry of `vocab`. `ids` has whole numbers: `ids: {tok} @ i32`. |
| `take(y, 0, over=r)` | One entry of `r`, counted from 0; `-1` is the last one, also in the text of the model. After `y = unflatten(x, tok, to=(j, r), sizes=(..., 2))` it is every second entry of `tok`. |
| `put(cache, slot, k, over=ctx)` | `cache` with the entries `slot` replaced by `k`. |
| `convert(x, to=bf16)` | The same values, with another [element type](#element-types). |

`sort` is not standard in the IR, and neither is [an operation of your own](#operations-of-your-own). If a model calls one, `build` also writes [its `op` line](../logical/README.md#operations-of-your-own), and a device program must [compute it](../../../docs/extending.md#an-instruction).

A new axis such as `t` is also a type parameter of the function: `def attention[tok, hidden, t](…)`. It gets no size in `build`.

A value never changes, so there is no `x += y`. `x = x + y` makes a new value and calls it `x`.

### Element types

How the cells of a tensor are stored stands after its shape, with an `@`:

```python
from moonlet.dtypes import bf16, f32, i32


def net[tok, vocab, hidden](ids: {tok} @ i32, p: Net[vocab, hidden] @ bf16) -> {tok, hidden} @ bf16:
    x = take(p.embed, ids, over=vocab)
    y = rmsnorm(convert(x, to=f32), over=hidden)
    return convert(y, to=bf16)
```

- `Net[…] @ bf16` is for all weights in the group that do not say their own.
- An input or weight that says nothing is `f32`. A function that is called takes what it is given; if it says an element type, it must be given that one.
- Nothing is converted by itself: `a * b` needs the same type on both sides.
- `DType("nvfp4")` is one that another program adds. If cells along an axis share a scale, write `nvfp4(hidden)`. `check` and `compile` in this package know only the types in `moonlet.dtypes`.

### Operations of your own

`op` says which shapes go into an operation and come out, and what happens to each axis. The name and the inputs are those of the function below it. This is [`examples/own_operation.py`](examples/own_operation.py):

```python
"""A model with two operations that moonlet does not have."""

from moonlet.model import build
from moonlet.ops import Axis, NewAxis, op, take
from moonlet.weights import Tensor


@op("x{*} -> {*}")
def gelu(x: Tensor): ...


@op("x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over")
def largest(x: Tensor, *, over: Axis, k: NewAxis): ...


def strongest[tok, expert, best](x: {tok, expert}, weight: {expert}) -> {tok, best}:
    v, i = largest(gelu(x), over=expert, k=(best, 2))
    return v * take(weight, i, over=expert)


if __name__ == "__main__":
    print(build(strongest, {"tok": 8, "expert": 6}).text, end="")
```

```console
$ python examples/own_operation.py
dim tok:8, expert:6

op gelu x{*} -> {*}
op largest x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

strongest(x : {tok, expert}, weight : {expert}) -> {tok, best}:
  v, i = largest(gelu(x), over=expert, k=best:2)
  return v * weight[expert=i]
```

- `{*, over}` is a shape with the axis `over` and any others. `whole over` says that a device needs all of that axis. `{*, k} i32` has whole numbers. [The logical program](../logical/README.md#operations-of-your-own) has the same line.
- The head repeats the definition for your editor: values first, and after the `*` what a call says by name. If the two differ, `build` shows the head that fits.
- A new axis gets its size in the call: `k=(best, 2)`. For `n=number` and `eps=decimal`, the head has `n: int` and `eps: float`, which can have a default.
- There is nothing to run, so the body is `...` or a text about the operation.

### Functions and layers

Functions call each other as usual, also from other files. A function can be called with other axes than it was written with: the axes of the weights and shapes decide, and if they leave a choice, equal names do.

```python
class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer], cfg: Config):
    for q in p.layers:
        x = block(x, q, cfg.causal)
    return x
```

`Stack` is one group of weights for each entry of an axis. The loop above stays a loop in the text: `x = repeat block over layer (x, p.layers)`. Its body has to be one call, with what goes from layer to layer first. `p.layers[:4]` are the first four layers.

### Settings

Every input without a shape or weights is a setting, such as `cfg` above. An `if`, a `for` and arithmetic with settings are done by `build`, so only their result is in the text. This also writes out layers one by one: `for i in range(len(p.layers)): x = block(x, p.layers[i])`.

A weight of the type `… | None` is only in the model if the model reads it. In [`examples/mixed.py`](examples/mixed.py), one setting decides whether there are layers with experts.

### Layers that are ready

`moonlet.layers` has `norm`, `rope`, `attention`, `mlp` and `block`, and the weights `Attention`, `Mlp` and `Block`. `norm` and `block` have a setting `eps`, which is 1e-5 if you do not give it. `attention` and `block` need two more: `causal`, whether a token sees only those before it, and `scale`, the factor of the scores, which is `hd**-0.5` in most models. [`examples/llama.py`](examples/llama.py) is all of Llama 3 in two dozen lines.

### Compiling for several devices

`compile` divides the model as a [placement](../../compiler/compile/README.md#placements) says over the devices of a topology. This is [`examples/two_chips.py`](examples/two_chips.py):

```python
"""The model of mlp.py for two chips, each with half of ffn."""

from mlp import mlp

from moonlet.model import build

TOPOLOGY = """\
level chip device
level node = chip × 2  nvswitch bw=900
"""

PLACEMENT = """\
place mlp on G:
  chip: ffn
"""

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    print(model.compile(TOPOLOGY, PLACEMENT).text, end="")
```

The result is a `System`, the same file that `moonlet compile` writes. It has the `text`, `save(path)`, `warnings` and `gathers`, which says what the compiler [gathers by itself](../../compiler/compile/README.md#gathering-in-the-middle) and how many bytes that is.

- For a topology or placement in a file, give a `Path`. The `use` lines of a placement are not followed.
- Without a placement, every device computes everything.
- The result is [compared with the model](../../compiler/compile/README.md#the-result-is-compared-with-the-model). If it computes something else, which is a mistake of the compiler, `compile` raises `RuntimeError`. `compare=False` leaves this out.

### Running it for every token

`start` starts one process on this computer for each device, and `run` can be called as often as you like. Weights and caches stay on the devices. This is [`examples/decode.py`](examples/decode.py):

```python
"""A model with a cache that stays on two chips, and is run for one token after the other."""

from moonlet.dtypes import i32
from moonlet.model import UpTo, build
from moonlet.ops import dot, outer, put, rename, softmax

TOPOLOGY = """\
level chip device
level node = chip × 2  nvswitch bw=900
"""

# each chip has half of the heads, also of the new cache
PLACEMENT = """\
place decode on G:
  chip: head
  chip: cache.new.head
"""


def decode[tok, head, h, ctx, t](
    x: {tok, h},
    w: {head, h},
    cache: {ctx, head, h},
    slot: {tok} @ i32,
):
    cache = put(cache, slot, outer(x, w), over=ctx)
    seen = rename(cache, ctx, to=t, until=slot[tok])
    y = dot(softmax(dot(x, seen, over=h), over=t), seen, over=t)
    return y, cache


if __name__ == "__main__":
    system = build(decode, {"tok": UpTo(3), "head": 2, "h": 2, "ctx": 4}).compile(TOPOLOGY, PLACEMENT)
    empty = [[[0.0] * 2] * 2] * 4
    with system.start(w=[[1, 2], [3, 4]], cache=empty) as p:
        for slot, x in enumerate([[1, 0], [0, 1], [1, 1]]):
            y = p.run(x=[x], slot=[slot])
            print(slot, [[round(n, 3) for n in head] for head in y.tolist()[0]])
        print(p.read("cache").tolist())
```

```console
$ python examples/decode.py
0 [[1.0, 0.0], [3.0, 0.0]]
1 [[0.119, 1.762], [0.054, 3.928]]
2 [[0.755, 1.82], [2.86, 3.931]]
[[[1.0, 0.0], [3.0, 0.0]], [[0.0, 2.0], [0.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]]
```

- **What `start` gets stays** on the devices, and `run` gets the other inputs. Names such as `p.gate` go in a dictionary: `system.start({"p.gate": gate}, cache=empty)`.
- **A cache:** the result `cache.new` is the `cache` of the next run, and is not returned. For other names, `carry` has all pairs: `carry={"k": "kc"}` for the result `k` and the input `kc`. Such a result must be divided like its input, which the last line of the placement above does. If the devices cannot divide the axis equally, both have padding, and it is in no result.
- **Values** are arrays of NumPy, or anything else that a `memoryview` can be made of, or numbers in lists. For a tensor of PyTorch, write `x.numpy()`. Nothing is rounded: a number that the element type does not have is refused, such as 0.1 for `f32`. Write `x.astype("float32")`.
- **Results** are `memoryview`s: `numpy.asarray(y)` makes an array without a copy. `bf16` comes back as `f32`.
- **A wrong input** raises `ValueError` or `TypeError`, and you can go on.
- **If a device fails,** `RuntimeError` says why, all devices end, and the caches are lost. Ctrl-C ends them too. `p.read("cache")` gives you a copy of a cache.
- **It computes on the CPU**, to find out whether a model and its placement are right. It is not fast. For a device of another kind, name its program: `system.start(…, device_programs={"chip": "./my-device"})`. This is the option `--device-program` of [`moonlet run`](../../../docs/running.md#different-kinds-of-devices); [`f32-memory`](../../../examples/f32-memory) and [`cuda`](../../../examples/cuda) are such programs.
- An input whose name is that of an argument, such as `limit` or `device_programs`, goes in the dictionary too.

### Mistakes

They are shown at the Python code, all that can be found at once. This is [`examples/mistakes.py`](examples/mistakes.py):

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
$ python examples/mistakes.py
examples/mistakes.py:17:9: mlp needs more: p
  | y = mlp(x)
  |     ^^^^^^
  help: it is called as mlp(x, p)
examples/mistakes.py:18:25: there is no axis hiden in model
  | z = softmax(x, over=hiden)
  |                     ^^^^^
  help: did you mean hidden?
examples/mistakes.py:13:21: * needs one side to have all axes of the other. Left is {tok, hidden}, right is {hidden, ffn}
  | return dot(silu(x * p.gate), p.down, over=ffn)
  |                 ^^^^^^^^^^
  help: to multiply matrices, write dot(x, p.gate, over=hidden). To multiply without a sum, matching along hidden, write outer(x, p.gate)
  in mlp, called in examples/mistakes.py:19: return x + mlp(x, p)
```

What `check()` and `compile` find is shown in the same way, for a topology or placement at its own lines. If the placement does not fit a computation, that is shown at the Python code too, and `divided in` names the lines of the placement. The files in [`tests`](tests) have many more, each with what is said under the line.

## What it cannot do

- **Stop inside of a model.** The devices run the compiled program, not your functions, so there are no breakpoints and no `print` in them. Look at the text instead.
- **Conditions on tensors.** `if x > 0` is an error, and so is a loop whose length depends on a tensor.
- **Training.** There are no gradients, losses or optimizers.
- **Most of Python.** A model function has assignments to names, calls, `+`, `-`, `*` and `/`, `return`, `if`, and `for`. Everything else is refused, also in a branch that is not taken: `while`, `+=`, `with`, lambdas, methods, comprehensions, and calls of other Python functions.

## What to know

- **Source is needed.** Functions typed into the Python prompt, made with `exec`, or written as a lambda are refused. If a file has changed since it was imported, that is an error too.
- **Decorators:** what counts is the function that comes out. If it is a wrapper, it is refused. `op` is the only one that means something here, and has to stand alone.
- **From outside of a function**, only what cannot change may be used: numbers, texts, tuples, enums, frozen dataclasses, functions and modules. The same goes for defaults. Pass everything else as an argument.
- **Imports are statements at the top of a file.** What comes from `importlib.import_module`, `__import__` or a module made by a program is refused in a model, so that the file always says what the model is made of.
- **Settings are read once**, in `build`. Changing them later does not change the text. The same code and settings always give the same text.
- **Equal names** in two files get a number in the text: `mlp`, `mlp_2`. A function called like an operation gets a `_`: your own `softmax` is `softmax_`.
- **Two axes of a function have to be two axes in a call.** `f(x, x)` is refused for `def f[a, b](x: {a}, y: {b})`. Rename one of them first.
- **Some names are taken:** `and`, `convert`, `cut`, `dim`, `flatten`, `join`, `over`, `params`, `rename`, `repeat`, `return`, `same`, `shift`, `unflatten`, `where`. The functions `convert`, `unflatten`, `flatten`, `cut`, `join` and `rename` can still be called.

### Logs of a PyTorch program

`moonlet.torch` writes down what a program for `torch.distributed` does, and [`moonlet follow`](../../../docs/comparing.md#did-a-pytorch-program-do-what-the-ir-says) says whether that is what an IR file says. It needs PyTorch 2.14 to 2.16. The rest of the package needs no PyTorch, and `import moonlet` does not import this module.

```python
from moonlet.torch import Log

with Log("logs", model):  # an nn.Module: its weights and what forward is given are the inputs
    y = model(x)

with Log("logs") as log:  # a function
    y = log.call(f, x, w)
```

`names={"up_proj.weight": "up"}` is for inputs that the IR file calls something else ([more](../../../docs/tools-reference.md#following-a-run)). `{"q_proj.weight": "q[heads·hd, hidden]"}` also says the axes of the tensor: here two of them are one dimension, and `heads` counts most. `*` can be typed for `·`. `log.input` and `log.result` say single tensors.

Of a `DTensor`, the log has the piece of this rank, where it begins, and the operations and collectives that PyTorch does with the pieces. It is no input of the log if the pieces are parts of a sum (`Partial`), or if its cells are not next to one another in the whole tensor. A warning says so.

### Editors and type checkers

Python accepts a set as an annotation, but type checkers do not know it as a type. These two lines at the top of a file turn that message off, and so does `invalid-type-form = "ignore"` under `[tool.ty.rules]` in `pyproject.toml`:

```python
# pyright: reportGeneralTypeIssues=false
# mypy: disable-error-code="valid-type, misc"
```

What is left works, as tried with pyright, mypy and ty: misspelled axes, weights that do not exist, and missing arguments such as `over=` are found while you type. Shapes are only checked by `build`. For a weight of the type `… | None`, checkers ask for a test against `None`, which a model function cannot have; add `# type: ignore` there.

## Inside of the package

### How text is written

`_eval/` never writes lines. It makes a tree of components, and `_text/render.py` writes them when `Model.text` is first read. Only that file knows about indents and widths.

| Component | What it does |
|---|---|
| `concat(a, b)` | one after the other |
| `join(", ", parts)` | the same with something in between |
| `Section(head, body)` | a line, and lines that are indented below it |
| `Rows(" : ", rows)` | lines whose columns begin at the same place |
| `Hanging(start, parts, end)` | one line, or one for each part if that is too long |
| `Document(sections)` | an empty line between sections |

`Mark` remembers the Python code behind a text. `Axis` and `Call` are names that are known only at the end.

### Tests

```console
$ pip install . --group dev
$ pytest
$ ruff check
$ ruff format --check
$ ty check
```

Each file in `tests` is about one subject, with models that are right and models that are not. For the second kind, comments under the lines have what is said, and the test compares them. After a change of the words, `pytest --write` writes them again.

### The parts

Inside of `src/moonlet`, each part only imports those above it:

| Part | What it does |
|---|---|
| `errors.py` | what a user is told about a mistake, with the place in the Python file |
| `running.py` | the devices that `System.start` starts, and the values that go there and back |
| `weights.py`, `ops.py`, `layers.py` | what models are written with; nothing in them runs |
| `_source/` | finds and reads the source: files, imports, grammar, the types in heads |
| `_text/` | text as components, writing it at the end, which Python code wrote each part, checking and compiling it |
| `_eval/` | evaluates the source: names, expressions, operations and their definitions, calls, lines, loops, groups of weights |
| `model.py` | `build`, which puts them together |
| `torch/`, `_log_names.py` | write the log of a PyTorch program; need nothing of the others |

Users import from the modules without `_`: `from moonlet.ops import dot`. The package itself shows only these modules.

`py.typed` is empty on purpose. It tells type checkers to use the types of this package; without it, mypy finds no wrong call.

Written in Rust is only what is in `src/*.rs`: `programs.rs` calls the crates [`moonlet-logical`](../logical) and [`moonlet-compile`](../../compiler/compile), `operations.rs` says which operations there are, and `running.rs` calls [`moonlet-device`](../../runtime/device). Install again after changing them, or any of the Python files; with `pip install -e .`, only after changes in Rust.
