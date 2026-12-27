# Overview

With Moonlet you **plan how a model is divided over devices**, see it, and check that your PyTorch code does the same.

You write what the model computes, and which axis goes over which devices, in Python. Moonlet makes a *plan* from this: which piece of each value a device has, and where the devices communicate. A program in PyTorch can be checked against it.

![You write three things: the model, the placement and the topology. compile makes one plan from them, for all devices. show draws the plan, start runs it on this computer, and follow compares a PyTorch program with it.](images/overview.svg)

## In a few lines

What is computed, on which devices, and how it is divided over them:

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

`compile(placement)` makes the plan. `plan.follow` compares it with what a run in PyTorch did, from the log of two processes:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ python plan.py
$ python check_run.py logs/no-reduce
different
  rank 0 1, distributed.py:19: mlp.p is only this rank's part of a sum, and distributed.py:34 uses it before an all_reduce adds up the parts. The run never does that one, nvswitch:ar1 in the plan
  help: add up what distributed.py:19 makes with an all_reduce over the ranks [0, 1], before distributed.py:34 uses it
```

The two processes, `rank 0 1`, forgot an `all_reduce`, the step in which they add up their parts of a sum. PyTorch gave no error: the shapes are right, and only the numbers are wrong. The plan as a page, to play with:

<!-- page: plan.html at step 6 -->

- **step 5**: the last product sums over half of the numbers on each chip. So each has only a part of the sum `mlp`: *value 1 of 2 parts*, drawn as striped sheets.
- **step 6**: an `all_reduce` adds the two parts. The program never did this.

## What it is made of

| | In Python | What it says |
|---|---|---|
| **model** | `build(mlp, …)` | what is computed |
| **topology** | `Topology(…)` | the devices, and what connects them |
| **placement** | `Placement(model, chips, …)` | which axis goes over which devices |
| **plan** | `compile(placement)` | what every device does |

Each of them is also a [text file](files.md), for other languages and for programs that change a plan.

## Where to go

[Install](install.md) Moonlet first. Then:

- **You want to divide a model.** [Getting started](getting-started.md) does it once, and the pages under "Basics" show how to do it with your own model, up to running it.
- **You have PyTorch code for several devices.** [Check a PyTorch layer, step by step](pytorch.md) finds out if it is right. To write a PyTorch module as a model, or let an agent do it, there is the skill [`pytorch-to-moonlet`](../skills/pytorch-to-moonlet/SKILL.md).
- **You want to copy something.** [All examples](examples.md) has small tasks from the model to the plan.

What you do not need at first is under "Advanced": [larger models](advanced/models.md), [other ways to divide](advanced/placements.md), [which placement is better](advanced/faster.md). The [text files](files.md) of a plan, and how to [add](extending.md) an instruction or a device, are under "Files and extensions".

What was measured, and how far off the estimates were, is under [Benchmarks](benchmarks.md).

To look something up: the [operations](models/operations.md) of a model, the [commands](commands.md), what does [not work yet](status.md), and the [specification](../SPEC.md).

## What it does not do

It does not look for the best way to divide a model, it cannot plan training, and it is not a fast way to run a model. [Status and limits](status.md) has the whole list.
