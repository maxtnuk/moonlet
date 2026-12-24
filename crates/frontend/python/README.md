# moonlet for Python

Write a model as Python functions over named axes, and get a [logical program](../../../docs/models.md): one text file with the whole model, before anyone thinks about devices. **Your functions are never run.** The package reads their source and evaluates it. Nothing is traced, so functions, names and loops over layers are still there in the text.

| You want to | Read |
|---|---|
| write a model | [Writing a model in Python](../../../docs/python.md), with a page for each task |
| check a program for `torch.distributed` | [Checking your PyTorch code](../../../docs/pytorch.md); its log is written by [`moonlet.torch`](#logs-of-a-pytorch-program) |
| change the package | [Inside of the package](#inside-of-the-package) |

Install it from this folder with `pip install .`. It needs Python 3.14 or newer. The checker inside is written in Rust, so installing from source also needs [Rust](https://rustup.rs) 1.100 or newer.

## Logs of a PyTorch program

`moonlet.torch` writes down what a program for `torch.distributed` does, and [`moonlet follow`](../../../docs/comparing.md#did-a-pytorch-program-do-what-the-ir-says) says whether that is what an IR file says. It needs PyTorch 2.14 to 2.16. The rest of the package needs no PyTorch, and `import moonlet` does not import this module.

```python
from moonlet.torch import Log

with Log("logs", model):  # an nn.Module: its weights and what forward is given are the inputs
    y = model(x)

with Log("logs") as log:  # a function
    y = log.call(f, x, w)
```

`names={"up_proj.weight": "up"}` is for inputs that the IR file calls something else ([more](../../../docs/pytorch/names.md)). `{"q_proj.weight": "q[heads·hd, hidden]"}` also says the axes of the tensor: here two of them are one dimension, and `heads` counts most. `*` can be typed for `·`. `log.input` and `log.result` say single tensors.

Of a `DTensor`, the log has the piece of this rank, where it begins, and the operations and collectives that PyTorch does with the pieces. It is no input of the log if the pieces are parts of a sum (`Partial`), or if its cells are not next to one another in the whole tensor. A warning says so.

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
