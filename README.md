# Moonlet

**Write down how a model is divided over many devices. Moonlet checks it before it runs, and checks that your PyTorch code does the same.**

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

You write what a model computes, and which axis is divided over which devices. Moonlet makes a *plan* from this: which piece of each value a device has, and where the devices communicate. You do not need PyTorch for that. If you have a program in PyTorch, `plan.follow` says whether it does what the plan says.

## An example

A layer in PyTorch, on two processes. Each has half of the `ffn` cells of the weights:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

Each process has only a part of the last sum, so the `all_reduce` has to add them up. Without it nothing fails: the shapes are right, and only the numbers are wrong. To find such a mistake, say what the layer computes, and how it is divided:

```python
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "ffn"})
```

`dot(x, gate, over=hidden)` is a matrix product that sums over the axis `hidden`, and `{"chip": "ffn"}` gives each chip a piece of `ffn`. `compile(placement)` makes the plan, and `plan.follow` compares it with the log of a run without the `all_reduce`:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ python check_run.py logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

It names the line of the Python file, and the line of the plan that nobody did. [The page of the plan](docs/plan/page.md) says why the plan has that line. The pages about [your PyTorch code](docs/pytorch.md) go through all of this, up to a test in CI.

## Install

You need Python 3.14 or newer and [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself. Moonlet is not on PyPI or crates.io, so install it from a copy of this repository:

```bash
pip install numpy ./crates/frontend/python   # to divide a model, run it, and check PyTorch code
cargo install --locked --path crates/tools   # the command moonlet, for the files behind a plan
```

[Install Moonlet](docs/install.md) says more.

## Documentation

**[The documentation](docs/README.md)** begins with an overview, and says what to read for what you want to do. The first pages for most people:

- [Getting started](docs/getting-started.md), if you want to divide a new model
- [Check a PyTorch layer, step by step](docs/pytorch.md), if you have a program for several devices
- [Read a plan](docs/plan.md), if you were given one
- [All examples](docs/examples.md), to copy something that is like your task
- the skill [`pytorch-to-moonlet`](skills/pytorch-to-moonlet/SKILL.md), to write a PyTorch module as a model, or let an agent do it

It reads well on GitHub. `mdbook build` makes a book of it, with a table of contents and a search. The rules of the format are in the [specification](SPEC.md).

## What it does not do

This is an early version, and the format may change.

- **It does not look for the best way to divide a model.** You decide that.
- **It cannot plan training.** It knows no backward pass.
- **It does not read a model from PyTorch.** You write the model as a short text or in Python.
- **It is not a fast way to run a model.** Plans run on the CPU of one computer, to check them. [One example](examples/cuda/src/lib.rs) runs on an NVIDIA GPU.
- **It has not been tried on a large model.** The largest that has been run is SmolLM2-135M, on three processes of a CPU.

[Status and limits](docs/status.md) has the whole list.

## Other tools

Most ideas in Moonlet are not new. [Shardy](https://github.com/openxla/shardy/blob/main/docs/sharding_representation.md#unreduced-axes) and [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md#placement-restrictions) mark partial sums too, and [PartIR](https://arxiv.org/abs/2401.11202) keeps the placement apart from the model.

| You want to | Look at |
|---|---|
| divide a program in JAX or PyTorch | [Shardy](https://github.com/openxla/shardy#status), the default in JAX, or [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md) in PyTorch |
| check PyTorch training code, with its gradients | [spmd_types](https://github.com/meta-pytorch/spmd_types) |
| verify that a divided model computes the same as the original | [TrainVerify](https://arxiv.org/abs/2506.15961), [Scalify](https://arxiv.org/abs/2509.10694) |
| have a good placement found for you | [PartIR](https://arxiv.org/abs/2401.11202), [DistIR](https://arxiv.org/abs/2111.05426) |

## Licence

Copyright The Moonlet Authors. Licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE).
