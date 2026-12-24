# Moonlet

**Write down how a model is divided over many devices. Moonlet checks it before it runs, and checks that your PyTorch code does the same.**

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

You write what a model computes, and which axis is divided over which devices. Moonlet makes a *plan* from this, in one text file: which piece of each value a device has, and where the devices communicate. You do not need PyTorch for that. If you have a program in PyTorch, `moonlet follow` says whether it does what the plan says.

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

```console
$ cat examples/llama-mlp/mlp.logical.moonlet
mlp(x : {tok:6, hidden:4}, gate : {ffn:16, hidden}, up : {ffn, hidden}, down : {hidden, ffn}):
  wide = silu(x *[hidden] gate) * (x *[hidden] up)
  y = wide *[ffn] down
  return y
$ tail -n 2 examples/llama-mlp/two-chips.place.moonlet
place mlp on G:
  chip: ffn
```

`x *[hidden] gate` is a matrix product that sums over the axis `hidden`, and `chip: ffn` gives each chip a piece of `ffn`. Make the plan, and compare it with the log of a run without the `all_reduce`:

```console
$ moonlet compile examples/llama-mlp/two-chips.place.moonlet -o plan.system.moonlet
$ moonlet follow plan.system.moonlet examples/llama-mlp/logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

It names the line of the Python file, and the line of the plan that nobody did. [`moonlet show`](docs/reading-the-ir.md#why-a-line-communicates) with the name of a line says why the plan has that line. [Checking your PyTorch code](docs/pytorch.md) goes through all of this step by step, up to a check in CI.

## Install

You need [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself. Moonlet is not on crates.io, so install it from a copy of this repository:

```bash
cargo install --locked --path crates/tools   # puts moonlet on your PATH
```

Without installing, write `cargo run -q --bin moonlet --` in place of `moonlet`. The commands in the documents start in the folder of the repository.

## What do you want to do?

| You want to | Read |
|---|---|
| know if your PyTorch code for several devices is right | [Checking your PyTorch code](docs/pytorch.md) |
| write a PyTorch module as a model, or let an agent do it | [The skill `pytorch-to-moonlet`](skills/pytorch-to-moonlet/SKILL.md) |
| decide how to divide a new model, and see what that costs | [Getting started](docs/getting-started.md) |
| understand a plan, and the messages of `check` and `show` | [Reading the IR](docs/reading-the-ir.md) |
| run a plan on this computer, with one process for each device | [Running](docs/running.md) |
| know if two plans compute the same, and what takes time | [Comparing](docs/comparing.md) |
| add an instruction, a kind of device or a compiler pass | [Extending](docs/extending.md) |
| know what does not work yet | [Status and limits](docs/status.md) |

To look something up: [models as text](crates/frontend/logical/README.md) or [in Python](crates/frontend/python/README.md), [placements](crates/compiler/compile/README.md), [cost](crates/compiler/cost/README.md), the [tools reference](docs/tools-reference.md), and the [specification](SPEC.md) of the IR. Longer examples are [a mixture of experts](examples/moe/README.md) and [attention with a memory of fixed size](examples/linear-attention/README.md).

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
