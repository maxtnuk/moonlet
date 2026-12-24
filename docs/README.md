# Moonlet

Moonlet is a language for saying **how a model is divided over many devices**, with tools that check it.

You write what the model computes, and which axis goes over which devices. Moonlet makes a *plan* from this: one text file that says which piece of each value a device has, and where the devices communicate. A plan can be checked before anything runs, and a program in PyTorch can be checked against it.

## In a few lines

What is computed, and how it is divided over two chips:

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

What a run in PyTorch did, compared with the plan of these two:

```console
$ moonlet compile examples/llama-mlp/two-chips.place.moonlet -o plan.system.moonlet
$ moonlet follow plan.system.moonlet examples/llama-mlp/logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

The program forgot an `all_reduce`. PyTorch gave no error: the shapes are right, and only the numbers are wrong.

## Where to go

[Install](install.md) Moonlet first.

| You want to | Read |
|---|---|
| know if your PyTorch code for several devices is right | [Checking your PyTorch code](pytorch.md) |
| write a PyTorch module as a model, or let an agent do it | [The skill `pytorch-to-moonlet`](../skills/pytorch-to-moonlet/SKILL.md) |
| write down what a model computes | [Writing a model](models.md), or [in Python](python.md) |
| divide a new model, and see what that costs | [Getting started](getting-started.md), then [Writing a placement](placements.md) |
| understand a plan, or a mark in it | [The plan](plan.md) |
| run a plan on this computer | [Running a plan](running.md) |
| know if a plan that you changed still computes the same | [Is it still the same?](comparing.md) |
| know what takes the time | [Measure the times](running/times.md), or [estimate it](cost.md) for other hardware |
| add an instruction, a kind of device or a compiler pass | [Extending](extending.md) |

To look something up: models [as text](models/operations.md) or [in Python](python/operations.md), [cost](cost.md), the [commands](commands.md), and the [specification](../SPEC.md). Longer examples are [a mixture of experts](../examples/moe/README.md) and [attention with a memory of fixed size](../examples/linear-attention/README.md).

## What it is made of

| | File | Who writes it |
|---|---|---|
| **model** | `.logical.moonlet` | you, as text or in Python |
| **topology** | `.topo.moonlet` | you: the devices, and what connects them |
| **placement** | `.place.moonlet` | you: which axis goes over which devices |
| **plan** | `.system.moonlet` | `moonlet compile` |

A plan is all that the other tools need. It has everything in it, also the topology. The usage of the commands calls it the system file.

## What it does not do

It does not look for the best way to divide a model, it cannot plan training, and it is not a fast way to run a model. [Status and limits](status.md) has the whole list.
