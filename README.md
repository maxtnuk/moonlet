<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/logo-dark.svg">
    <img src="docs/logo/logo.svg" alt="Moonlet" width="420">
  </picture>
</h1>

<div align="center">

**Plan how a model is divided over devices, see it, and check that your PyTorch code does the same.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-6b4fa3)](LICENSE)
[![Python 3.14 or newer](https://img.shields.io/badge/python-3.14+-6b4fa3)](docs/install.md)
[![Status: experimental](https://img.shields.io/badge/status-experimental-d9731a)](docs/status.md)

[Documentation](https://maxtnuk.github.io/moonlet/) · [Getting started](https://maxtnuk.github.io/moonlet/getting-started.html) · [Check PyTorch code](https://maxtnuk.github.io/moonlet/pytorch.html) · [Examples](https://maxtnuk.github.io/moonlet/examples.html) · [Benchmarks](https://maxtnuk.github.io/moonlet/benchmarks.html) · [Specification](https://maxtnuk.github.io/moonlet/spec.html)

</div>

> [!WARNING]
> **Moonlet is experimental and under active development.** The Python names and the format of the files can change in any release: [status](docs/status.md).

It is for people who write the code that divides a model themselves, with `torch.distributed`. It does not look for the best way to divide one: [other tools](docs/other-tools.md) do.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/forgotten-dark.svg">
  <img src="docs/images/forgotten.svg" alt="Left, a PyTorch function: line 19 is y = x @ W, line 20 returns y + b. Right, its plan: matmul, all_reduce, add. The function has no all_reduce, and the answer of plan.follow names lines 19 and 20.">
</picture>
</p>

## Plan

This makes the plan in the picture. The layer is a product and a bias, and each axis has a name. `{"chip": "h"}` divides `h` over two chips:

```python
def layer[tok, h, c](x: {tok, h}, W: {h, c}, b: {c}) -> {tok, c}:
    return dot(x, W, over=h) + b


model = Model(layer, {"tok": 5, "h": 8, "c": 3})
chips = Topology("chip").group("node", 2, "nvlink")
plan = Placement(model, chips, {"chip": "h"}).compile()
```

`compile` finds out what the chips have to send. Here each has only a part of the sum, `dot.p`, so an `all_reduce` adds the parts, and `b` comes after it. `plan.show("bias.html")` draws this, and `print(plan)` says it in a few lines:

<!-- run:
cp -r examples/pytorch-bugs/bias my-bias && cd my-bias
python -c 'from plan import plan; print(plan)'
-->
```console
2 chips, all do the same
  each has   x: tok 5, h 4 of 8, f32
             W: h 4 of 8, c 3, f32
             b: c 3, f32
  computes   dot, add
  sends      all_reduce of dot, 60 bytes
```

A whole layer, with attention and an MLP, takes about 20 lines of Python.

Without PyTorch, `plan.start` runs the plan on this computer, with a process for each chip: [Getting started](docs/getting-started.md).

## Check

Now you write the layer in PyTorch, and forget the `all_reduce`. The numbers are wrong, but all shapes are right, and PyTorch gives no error:

```python
def forgotten(x, W, b):
    y = x @ W  # layer.py:19
    return y + b
```

[`record.py`](examples/pytorch-bugs/record.py) runs it with `torchrun`, also on CPUs, and [records it](docs/pytorch/record.md). [`plan.py`](examples/pytorch-bugs/bias/plan.py) compares the recording with the plan, by `plan.follow`, and prints:

<!-- run: python plan.py run/forgotten -->
```console
different
  rank 0 1, layer.py:19: `dot.p` is used at layer.py:20 before the ranks added up their parts
    note: the run never does this `all_reduce`, which is `nvlink:ar1` in the plan
  rank 0 1, layer.py:20: `add` of `dot.p` and `b`, before the ranks added up their parts
    note: the result `layer` at record.py:25 comes from this
  help: add up what layer.py:19 makes with an `all_reduce` over the ranks [0, 1], before layer.py:20 uses it
```

The first line names the mistake, on both ranks: the line that makes a part of the sum, and the one that uses it too early. The second one says that the wrong value ends in the result. The last one says how to repair it. With the `all_reduce` before `+ b`, it prints:

<!-- run: python plan.py run/fixed -->
```console
matches
```

The recordings are in this repository. So after [installing](#install) Moonlet you can try it without PyTorch: `cd examples/pytorch-bugs/bias && python plan.py run/forgotten`.

[Four mistakes that people reported](docs/examples.md#mistakes-that-people-reported) in real libraries are a bias that is added twice, a mean without the other ranks, a sum over the wrong ranks, and pieces in the wrong order. For your own layer: [Check a PyTorch layer, step by step](docs/pytorch.md).

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also gets Python 3.14, and [Rust](https://rustup.rs) 1.100 or newer. A program that is only [recorded](docs/pytorch/record.md#what-you-need) can run with Python 3.12, and needs PyTorch 2.14 to 2.16.

```bash
git clone https://github.com/maxtnuk/moonlet && cd moonlet
uv sync
source .venv/bin/activate
```

## Limits

`plan.follow` checks one forward call, and does not know every operation of PyTorch. [Limits](docs/limits.md) has the whole list, and [Status](docs/status.md) what it has been tried with.

## The name

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

## Licence

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright The Moonlet Authors.
