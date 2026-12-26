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

[Getting started](docs/getting-started.md) · [Documentation](docs/README.md) · [Check PyTorch code](docs/pytorch.md) · [Examples](docs/examples.md) · [Benchmarks](docs/benchmarks.md) · [Specification](SPEC.md)

</div>

> [!WARNING]
> **Moonlet is experimental and under active development.** The Python names and the format of the files can change in any release: [status and limits](docs/status.md).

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


model = build(layer, {"tok": 5, "h": 8, "c": 3})
chips = Topology("chip").group("node", 2, "nvlink")
plan = compile(Placement(model, chips, {"chip": "h"}))
```

`compile` finds out what the chips have to send. Here each has only a part of the sum, `dot.p`, so an `all_reduce` adds the parts, and `b` comes after it. `plan.show("bias.html")` draws this, and `print` says it in a few lines. To try it, [install](#install) Moonlet first, and start in the folder of this repository:

```console
$ cp -r examples/pytorch-bugs/bias my-bias && cd my-bias
$ python -c 'from plan import plan; print(plan)'
2 chips, all do the same
  each has   x: tok 5, h 4 of 8
             W: h 4 of 8, c 3
             b: c 3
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

[`record.py`](examples/pytorch-bugs/record.py) runs it with `torchrun`, also on CPUs, from the folder above `bias`, and [writes a log](docs/pytorch/record.md). [`plan.py`](examples/pytorch-bugs/bias/plan.py) compares the log with the plan, by `plan.follow`. The logs are in this repository, so you can try it without PyTorch, in the same folder `my-bias`:

```console
$ python plan.py logs/forgotten
different
  rank 0 1, layer.py:19: dot.p is only this rank's part of a sum, and layer.py:20 uses it before an all_reduce adds up the parts. The run never does that one, nvlink:ar1 in the plan
  rank 0 1, layer.py:20: add of dot.p and b, before the ranks added up their parts. The result layer at record.py:25 comes from this
  help: add up what layer.py:19 makes with an all_reduce over the ranks [0, 1], before layer.py:20 uses it
$ python plan.py logs/fixed
matches
```

The first line names the mistake, on both ranks: the line that makes a part of the sum, and the one that uses it too early. The second one says that the wrong value ends in the result. The last one says how to repair it.

[Four mistakes that people reported](docs/examples.md#mistakes-that-people-reported) in real libraries are a bias that is added twice, a mean without the other ranks, a sum over the wrong ranks, and pieces in the wrong order. For your own layer: [Check a PyTorch layer, step by step](docs/pytorch.md).

## Limits

- **One forward call** is checked. Gradients, speed and the kernels are not.
- **Code that a library divides** has been checked only in small tests: with `DTensor`, and [two layers of LitGPT](docs/examples/bias-in-litgpt.md).
- **`gloo` and NCCL** have been tried, NCCL on two GPUs of one computer. Several computers have not.
- **Not every operation** is [known](docs/pytorch/known.md). With another one, Moonlet computes both sides for a few small random inputs, which is no proof if they agree, or says `unclear`.

## Install

You need Python 3.14 or newer and [Rust](https://rustup.rs) 1.100 or newer. A program that only [writes a log](docs/pytorch/record.md#what-you-need) can run with Python 3.12, and needs PyTorch 2.14 to 2.16. In a copy of this repository:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install numpy ./crates/frontend/python
```

## The name

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

## Licence

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright The Moonlet Authors.
