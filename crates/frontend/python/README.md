# moonlet for Python

Write a model as Python functions over named axes, and get a [logical program](../../../docs/models.md): one text file with the whole model, before anyone thinks about devices. **Your functions are never run.** The package reads their source and evaluates it. Nothing is traced, so functions, names and loops over layers are still there in the text.

| You want to | Read |
|---|---|
| write a model | [Write a model in Python](../../../docs/python.md), with a page for each task |
| check a program for `torch.distributed` | [Check a PyTorch layer, step by step](../../../docs/pytorch.md); its log is written by [`moonlet.torch`](#logs-of-a-pytorch-program) |
| change the package | [Inside of the package](#inside-of-the-package) |

Install it from this folder with `pip install .`. It needs Python 3.14 or newer; [the logs](#logs-of-a-pytorch-program) also work with 3.12 and 3.13. The checker inside is written in Rust, so installing from source also needs [Rust](https://rustup.rs) 1.100 or newer.

## Logs of a PyTorch program

`moonlet.torch` writes down what a program for `torch.distributed` does, for `Plan.follow`: [Record a run](../../../docs/pytorch/record.md). It needs PyTorch 2.14 to 2.16. `Hardware.measure` of `moonlet.cost` needs any PyTorch with a GPU, and `Link.measure` any PyTorch. The rest of the package needs none, and `import moonlet` does not import this module.

Programs run with the Python that they have, so `moonlet.torch`, `Plan.of`, `Plan.follow` and `moonlet.view.show` work from Python 3.12 on. Everything for models says that it needs 3.14. The modules for both are listed in `pyproject.toml`, under `per-file-target-version`; they begin with `from __future__ import annotations`, import nothing else of the package, and have no newer syntax. `tests/test_old_python.py` looks at that. Before 3.14, `pytest` runs only the tests of these modules.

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

### Wheels

A wheel has the Rust part already compiled, so who installs it needs no Rust. This makes them for Linux, with the source archive, in `dist/`:

```console
$ pip install --group wheels
$ ./build_wheels.sh
$ pip install dist/moonlet-*_x86_64.whl
```

It needs `rustup`, and an x86_64 computer with Linux makes both wheels, for x86_64 and aarch64. No container is needed: [zig](https://ziglang.org), which comes with the first command, links for an older Linux than the one it runs on. The same commit gives the same files in any folder.

They install where glibc is 2.28 or newer (`manylinux_2_28`): Debian 10, Ubuntu 20.04, RHEL 8 and later. The wheels of PyTorch ask for the same. There is none for Alpine (musl), because PyTorch has none either; the source archive is not tried there. The workflow [`wheels.yml`](../../../.github/workflows/wheels.yml) runs the same script. Nothing publishes them.

### The parts

Inside of `src/moonlet`, each part only imports those above it:

| Part | What it does |
|---|---|
| `errors.py` | what a user is told about a mistake, with the place in the Python file |
| `_new_python.py` | says that Python is too old, for each module that needs 3.14 |
| `running.py` | the devices that `Plan.start` starts, and the values that go there and back |
| `topology.py`, `_given.py` | the devices as a value; where a part of a text was written |
| `weights.py`, `ops.py`, `layers.py` | what models are written with; nothing in them runs |
| `_source/` | finds and reads the source: files, imports, grammar, the types in heads |
| `_measure.py`, `_measure_torch.py` | the speeds of a GPU: what is computed from the times, and what takes them with PyTorch |
| `_link_torch.py`, `_link.py` | the same for a link between devices, and what users see of it |
| `_hardware.py` | how fast devices are, for estimates and pages |
| `_text/` | text as components, writing it at the end, which Python code wrote each part, and checking it |
| `placement.py` | how a model is divided over the devices, and compiling it |
| `cost.py` | the estimated times of a plan |
| `view.py` | a page with several plans, or with a run of a PyTorch program |
| `_eval/` | evaluates the source: names, expressions, operations and their definitions, calls, lines, loops, groups of weights |
| `model.py` | `build`, which puts them together |
| `torch/`, `_log_names.py` | write the log of a PyTorch program; need nothing of the others |

Users import from the modules without `_`: `from moonlet.ops import dot`. The package itself shows only these modules.

`py.typed` is empty on purpose. It tells type checkers to use the types of this package; without it, mypy finds no wrong call.

Written in Rust is only what is in `src/*.rs`: `checks.rs` calls [`moonlet-same`](../../compiler/same) and [`moonlet-follow`](../../compiler/follow), `pages.rs` calls [`moonlet-view`](../../compiler/view), `programs.rs` calls the crates [`moonlet-logical`](../logical) and [`moonlet-compile`](../../compiler/compile), `costs.rs` calls [`moonlet-cost`](../../compiler/cost), `operations.rs` says which operations there are, and `running.rs` calls [`moonlet-device`](../../runtime/device). Install again after changing them, or any of the Python files; with `pip install -e .`, only after changes in Rust.
