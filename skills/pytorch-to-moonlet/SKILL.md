---
name: pytorch-to-moonlet
description: Translate a PyTorch module, or a function on tensors, into a Moonlet model file (.logical.moonlet), and prove with random numbers that both compute the same. Use whenever someone wants PyTorch code (nn.Module, forward, attention, MoE, a Hugging Face model) as a Moonlet or "logical" model, wants a module placed on or divided over several devices with Moonlet, wants to check an existing .logical.moonlet against its PyTorch code, or has one that gives other values than the module, even if they do not mention a translation.
---

# From PyTorch to a Moonlet model

A model file says what is computed, with names for the axes, and nothing about devices. A wrong one can look right: `k` and `v` exchanged, another `eps`, a mask with one token too many all have the right shapes. So the translation is finished when the values have been compared, and not when `moonlet` accepts the file.

You need `moonlet` (the command), and Python with PyTorch and NumPy. Module and weights stay small and random: no checkpoint is needed.

## Steps

**1. Read** `forward` and every function that it calls, also those of libraries. Write down:

- which branches run with these settings (`training`, a cache or none, a mask or `None`), and take only those;
- the names and shapes of the weights and buffers. `nn.Linear` keeps {out, in}. Buffers with `persistent=False` are not in `state_dict()`;
- constants: `eps`, the base of a rotary embedding, scales, element types and conversions.

**2. Name the axes** for what they mean, not for their place. Follow them through every `view` and `transpose`: with names, most of these disappear. An axis has one size in the file, and a value cannot have an axis twice, so attention has `tok` and `t`.

**3. Write one line for each step**, in the order of `forward` and with its names, so that others can read both side by side. This is a whole file:

```text
dim batch:2, tok:5, hidden:6, ffn:7

params Mlp:
  gate, up : {ffn, hidden}
  down     : {hidden, ffn}

mlp(x : {batch, tok, hidden}, p : Mlp):
  wide = silu(x *[hidden] p.gate) * (x *[hidden] p.up)
  return wide *[ffn] p.down
```

`a *[hidden] b` multiplies and sums over `hidden`; `a * b` is for each cell. For everything else, read the part of [operations.md](operations.md) that you need: it has PyTorch and the same as a model, in pairs that were compared, from `view` and `softmax` to attention, rotary positions, caches, `topk` and convolutions, and a list of what is not there.

Give every axis another size, and no 1: then a wrong axis does not fit. Where the module forces two sizes to be equal, only the values can show it. `moonlet check <file>` checks names and axes, with the line of each mistake.

**4. Compare.** Do not write a script for this. Say in a file which tensor is which:

```python
import torch
from their_code import Mlp

def example():                       # called for each seed
    return Mlp(6, 7).eval(), (torch.randn(2, 5, 6),)

names = {"gate_proj.weight": "p_gate", "up_proj.weight": "p_up", "down_proj.weight": "p_down"}
```

```bash
python <this skill>/scripts/check.py example.py mlp.logical.moonlet
```

The weight `gate` of the group `p` is the input `p_gate`. An argument that has the same name in the model needs no line. `"layers.{layer}.up.weight": "p_layers_up"` is for all layers of `p.layers`. If the weight has two axes of the model in one dimension, as `q_proj` has the heads and their cells, `"p_q[heads·hd, hidden]"` says it, the one that counts most first; `*` can be typed for `·`. Arguments that are Python numbers count too. `--help` has the rest.

The script compares three seeds, and once small numbers, where a wrong `eps` shows. It exchanges inputs of the same shape to see that a mistake would be noticed, and gives random numbers to weights that begin as all 0 or 1. What stands under `open:` at the end was **not** proven, though the cells are the same: change the example or the model until the line is gone, or put it in the report.

If the module keeps something from call to call, such as a cache, compare a later call too: a second function in that file, chosen with `--example`, that makes the first call itself and returns the arguments of the next. If positions are wrong, the first call can still be right, because it starts at 0.

**5. If values differ,** `check.py` shows the steps of the model next to the lines of the module with the same cells, and the first step after which nothing is the same. Look there, correct the file, and compare again. Notes about topk come first: with equal scores, a right model can choose another one.

**6. Report**, briefly:

- the file, and what `check.py` printed: seeds, largest difference, and every line under `open:`;
- the settings and sizes that it holds for;
- what was left out (branches, dropout), and what was **not compared**.

## What not to do

- **Do not replace an operation by something similar**, such as exact `gelu` by its `tanh` form. If operations.md has no exact way, define an `op` line, or stop and say which line of the module it is and why. A translation that stops there is a useful answer. One that is quietly another model is not.
- **Do not raise the tolerance**, change the module, or leave out a result to make the comparison pass. Rounding is about 1e-6 of the largest cell; more is a mistake that has a place.
- **Do not guess** what a module does with a setting, or what is in a function that you have not read. If the code does not say it, ask, or write the assumption in the report.
- **Do not turn what the module computes into an input**, unless the caller gives it. A table of cosines as an input moves the question of whether it is right to somebody else. If no formula makes it, say so in the report.

## Several devices

Which device has what stands in a second file, the placement `two-chips.place.moonlet`, and the model stays as it is:

```text
place mlp on G:
  chip: ffn
```

`two-chips.topo.moonlet` has the devices: `level chip device`, and in the next line `level node = chip × 2  nvswitch bw=900`. Put the three files in one folder, with no other model in it. `moonlet compile <folder>` finds the communication that this needs, and writes the plan into `output` in the folder. If there is already a program for `torch.distributed`, compare the two: record a run with `moonlet.torch.Recorder`, which takes the same `names`, and then `print(Plan.of(Path("<folder>/output/two-chips.system.moonlet")).follow("run", inputs="inputs"))`, with `Plan` from `moonlet.model`. `inputs` is a folder with the whole weights as `gate.npy` and so on, or a dictionary of arrays. Only `matches` is a proof. Call `dist.all_reduce` on `y.contiguous()` if `y` is a slice or a transpose: gloo can give wrong numbers otherwise, without an error. In the repository of Moonlet, `docs/pytorch.md` goes through both, and `examples/llama-mlp` is an example.
