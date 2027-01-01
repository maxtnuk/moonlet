# moonlet for Python

Plan how a model is divided over devices, see it, and check that your PyTorch code does the same. The model is a Python function over named axes. **Your functions are never run.** The package reads their source and evaluates it.

**Moonlet is experimental and under active development.** The names and the format of the files can change in any release.

```python
from moonlet.model import Model
from moonlet.ops import dot, silu


def layer[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}) -> {tok, ffn}:
    return silu(dot(x, up, over=hidden))


print(Model(layer, {"tok": 8, "hidden": 4, "ffn": 16}))
```

```text
dim tok:8, hidden:4, ffn:16

layer(x : {tok, hidden}, up : {hidden, ffn}) -> {tok, ffn}:
  return silu(x *[hidden] up)

```

Install it with `uv sync` in the folder of the repository, or from this folder with `pip install .`. It needs Python 3.14 or newer, or 3.12 [only to record PyTorch programs](https://maxtnuk.github.io/moonlet/pytorch/record.html#what-you-need), and [Rust](https://rustup.rs) 1.100 or newer.

- To begin: [Getting started](https://maxtnuk.github.io/moonlet/getting-started.html), then [Put weights in a group](https://maxtnuk.github.io/moonlet/models/groups.html).
- To check a program for `torch.distributed`: [Check a PyTorch layer, step by step](https://maxtnuk.github.io/moonlet/pytorch.html).
- To install without Rust: [Build wheels of the Python package](https://github.com/maxtnuk/moonlet/blob/main/CONTRIBUTING.md#build-wheels-of-the-python-package).
- To change the package: [Contributing](https://github.com/maxtnuk/moonlet/blob/main/CONTRIBUTING.md). Each module says at its top what it does, and `PARTS` in [`test_package.py`](https://github.com/maxtnuk/moonlet/blob/main/crates/frontend/python/tests/test_package.py) which may import which.
