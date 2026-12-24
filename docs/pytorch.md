# Checking your PyTorch code

You have a layer that runs on several processes with `torch.distributed`. It runs, but is it right? This page goes from such a layer to a check that you can put into CI.

You write down two things: what the layer computes on one device, and how it is divided. Moonlet makes a *plan* from this: which piece of each value a device has, and where the devices communicate. Then your program runs once and writes a log, and `moonlet follow` compares the log with the plan. It finds, for example,

- a sum over the ranks that is missing, or done twice;
- pieces that are joined in the wrong order, or cut in the wrong place;
- a result that is used before `wait()`.

You need `moonlet` ([install](install.md)). The program that you check also needs the Python package, which works with Python 3.14 or newer and PyTorch 2.14 to 2.16: `pip install ./crates/frontend/python`, in the folder of the repository.

The example is the feed-forward layer of a Llama model, on two processes. Its logs are in the repository, so you can follow this page without PyTorch:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
```

This is the code that we check, from [`distributed.py`](../examples/llama-mlp/distributed.py). Each rank has half of the `ffn` cells of every weight:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

## 1. Write what the layer computes

The *model* is a short text. It says what the layer computes on one device, with a name for each axis:

```console
$ cat mlp.logical.moonlet
mlp(x : {tok:6, hidden:4}, gate : {ffn:16, hidden}, up : {ffn, hidden}, down : {hidden, ffn}):
  wide = silu(x *[hidden] gate) * (x *[hidden] up)
  y = wide *[ffn] down
  return y
```

- `x *[hidden] gate` multiplies and sums over `hidden`: a matrix product. `*` alone works on each cell.
- An axis needs its size only once. The sizes are those of the whole layer, not of the piece on one rank.
- `nn.Linear` keeps its weight as {out, in}, so `gate` is `{ffn, hidden}`.
- Copy the numbers of your code, such as the `eps` of a norm: `rmsnorm(x, over=hidden, eps=1e-6) * w`, where `w` is its weight. Without `eps`, it is 1e-5.

[Models](../crates/frontend/logical/README.md) has all operations. For a longer module, there is [a skill](../skills/pytorch-to-moonlet/SKILL.md), for an agent or for you: PyTorch and the same as a model in pairs, and a script that compares both on random numbers.

The model is what your code is measured by, so compare it with the layer on one device first. [`mlp.py`](../examples/llama-mlp/mlp.py) has written the weights and an input of the undivided layer to `inputs/`, and its result to `expected.npy`. Moonlet can run the model with the same inputs, on a topology with one chip:

```console
$ cat one-chip.topo.moonlet
level chip device
level node = chip × 1  nvswitch bw=900
$ moonlet compile one-chip.place.moonlet -o one-chip.system.moonlet
$ moonlet run one-chip.system.moonlet --inputs inputs --results out
1 devices, one process each: 2104806
mlp : {tok:6, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> print(np.allclose(np.load('out/mlp.npy'), np.load('expected.npy'), atol=1e-6))"
True
```

## 2. Write how it is divided

The *topology* says which devices there are, and the *placement* what is divided over them:

```console
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
$ cat two-chips.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
```

`chip` and `nvswitch` are only names, and `bw` is the speed of the link in GB/s. `chip: ffn` gives each chip a piece of `ffn`, in every input that has this axis. The first chip is rank 0.

**Attention** is usually divided by heads. Name the axes as the weights have them. If `wq`, `wk` and `wv` are `{qs, d}`, `{ks, d}` and `{vs, d}`, and the model takes `qs` apart into `head` and `hd`, no input has the axis `head`, and these lines divide the heads:

```text
chip: qs
chip: ks
chip: vs
```

The number of heads has to be a multiple of the number of chips; if not, the compiler stops and says so. If the weights are `{d, head, hd}`, it is one line, `chip: head`. The [compiler's README](../crates/compiler/compile/README.md#lines) has all lines that a placement can have.

## 3. Make the plan

```console
$ moonlet compile two-chips.place.moonlet -o two-chips.system.moonlet
$ moonlet show two-chips.system.moonlet
two-chips.system.moonlet: 2 devices, all do the same

         devices 0 1
load     4 values, 480
compute  5: matmul ×3, silu, mul
ar1      all_reduce mlp  tok:6 hidden:4, 96  among 0 1
return   mlp

in all   nvswitch ×1, gives 96, gets 96
held     736, at e1
```

The messages of the tools call the plan *the system*, as the name of the file does. Each row with a name, such as `ar1`, is communication. Here it is one `all_reduce` of the result, as in the code. If the plan has one that you did not expect, `moonlet show two-chips.system.moonlet nvswitch:ar1` says [why it is there](plan/why.md).

## 4. Write a log

Open a `Log` around **one** call of the layer. For a function:

```python
with torch.no_grad(), Log(folder, cells=True) as log:
    y = log.call(mlp, x, gate, up, down, reduce=folder != "logs/no-reduce")
```

The arguments are the inputs of the model, by their names, and what comes back is the result. For an `nn.Module`, the inputs are its weights and the arguments of `forward`:

```text
from moonlet.torch import Log

names = {"gate_proj.weight": "gate", "up_proj.weight": "up", "down_proj.weight": "down"}
with torch.no_grad(), Log("logs/right", layer, names=names, cells=True):
    y = layer(x)
```

- `names` is for weights that have another name in the plan. The names of the plan stand after `load`: `grep load two-chips.system.moonlet`.
- If the plan has two axes where the weight has one dimension, as for the heads of an attention, say so: `"q_proj.weight": "q[head·hd, hidden]"`.
- If the model has several layers, `"layers.{layer}.up.weight": "layers_up"` is for all of them. In the plan, that of layer 0 is `layers_up@0`.
- `cells=True` also writes the numbers of the inputs. Step 6 needs them.
- **A table that the model makes when it is built**, such as `inv_freq` of a rotary embedding, is older than the log, and the answer is `unclear`. Make it again while the log is open, with the same function: `layer.rotary.inv_freq = make_inv_freq()` before `y = layer(x)`. Or let the plan have it as an input.

Start the program as always. Each rank writes a file into the folder:

```bash
torchrun --nproc-per-node 2 distributed.py logs/right
```

## 5. Compare

```console
$ moonlet follow two-chips.system.moonlet logs/right
matches, if the inputs have the cells that the system says
  note: the run does not say which cells of down, gate, up each rank has, and they are taken for those of the system. --inputs compares them
```

The communication is right. Step 6 is about the condition.

Now the same without the `all_reduce`. Nothing fails, the shapes are right, and both ranks have a result:

```console
$ moonlet follow two-chips.system.moonlet logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

| Answer | What it means | Exit code |
|---|---|---|
| `matches` | Each rank computed what the plan says, and communicated as it says. If it did an `all_gather` and a sum for an `all_reduce`, or the other way round, a note says so. | 0 |
| `matches, if …` | The same, but on a condition. If it is about the inputs, go on with step 6. If it is about a function, [compare that alone](pytorch/function.md). | 1 |
| `different` | A rank does something else. The lines below say which ranks, and where in your file. The mistake can be some lines before the place that is named first. | 1 |
| `looks equal` | It met something that it does not know, or that the plan does not do in this way. With a few random inputs the results are the same, which is no proof. | 1 |
| `unclear` | It cannot say, and names the reason. Your program can still be right. | 1 |

**After `looks equal` or `unclear`, the line that is named need not be wrong.** It is where the comparison stopped. What you can do:

- **Write the model as your code computes it.** If the code has `x @ (a + b)` and the model `x *[hidden] a + x *[hidden] b`, the answer is `looks equal`, and names the `all_reduce` after it. With `x *[hidden] (a + b)` in the model, it is `matches`. Then make the plan again.
- **Write the step in your code in a form that is known.** Here is [the list](../crates/compiler/follow/README.md#what-is-understood). `reduce_scatter` and `all_to_all` are not known yet.
- **Take a function for one instruction** if it computes the same in [quite another form](pytorch/function.md).
- **For a convolution or a pooling,** use `F.pad` and `F.conv1d` in your code, and [`window`](../skills/pytorch-to-moonlet/operations.md#neighbours-along-an-axis) in the model. These two are known as the same. If either side has the windows in another way, the answer is mostly `unclear`.

**A tensor that is not contiguous** can come out of `dist.all_reduce` with wrong numbers and without an error: `y[:, :4]`, or `y.t()` on some of the ranks only. Gloo does this, also in `broadcast`, `reduce`, `scatter` and `reduce_scatter`. Call them on `y.contiguous()`. Without it, `moonlet follow` says `unclear`.

**`different` is about the plan.** If your code is right and the plan is not what you meant, change the model or the placement.

## 6. Check the pieces of the weights

In this run, both ranks took the *first* half of each weight. All shapes are right, and so is the communication:

```console
$ moonlet follow two-chips.system.moonlet logs/first-half; echo "exit code $?"
matches, if the inputs have the cells that the system says
  note: the run does not say which cells of down, gate, up each rank has, and they are taken for those of the system. --inputs compares them
exit code 1
```

The answer has a condition, so **the exit code is 1**. To check the condition, save the whole inputs, one file for each input of the plan: `inputs/gate.npy` for `load gate`. Write them from the undivided weights, and not with the code that cuts them. [`mlp.py`](../examples/llama-mlp/mlp.py) does it like this:

```python
        for name, weight in mlp.named_parameters():
            np.save(f"inputs/{name.removesuffix('_proj.weight')}.npy", weight)
```

A file has the axes of the plan. For a weight with `q[head·hd, hidden]` in `names`, save `weight.unflatten(0, (heads, -1))`.

```console
$ moonlet follow two-chips.system.moonlet logs/first-half --inputs inputs; echo "exit code $?"
different
  rank 1: 32 of 32 cells of gate are not those of inputs/gate.npy: at [ffn 8, hidden 0] 0.2576315999031067 and not 0.3300299048423767
  rank 1: 32 of 32 cells of up are not those of inputs/up.npy: at [ffn 8, hidden 0] -0.28027981519699097 and not 0.17048782110214233
  rank 1: 32 of 32 cells of down are not those of inputs/down.npy: at [hidden 0, ffn 8] 0.1440427303314209 and not 0.15812909603118896
exit code 1
$ moonlet follow two-chips.system.moonlet logs/right --inputs inputs; echo "exit code $?"
matches
exit code 0
```

## 7. In CI

Keep the model, the topology, the placement and the whole inputs next to the code. The inputs can be small and random: the check is about the program, not about trained weights. Then run this on every change:

```bash
set -e
rm -rf plan.system.moonlet logs/ci
moonlet compile two-chips.place.moonlet -o plan.system.moonlet
torchrun --nproc-per-node 2 distributed.py logs/ci
moonlet follow plan.system.moonlet logs/ci --inputs inputs
```

- **Always give `--inputs`.** Without it, the check fails also for a right run, because nobody has looked at the pieces of the weights.
- **Only `matches` passes.** `looks equal` and `unclear` fail too, although the program can be right. So a harmless change can fail the check: read the answer, and not only the exit code.
- **With [`ops=`](pytorch/function.md)** the exit code stays 1. Look at the first line instead: `moonlet follow … --inputs inputs | head -1` has to be exactly `matches, if decayed_sum is what decayed computes`.
- **Remove the old plan first,** as above: `moonlet compile -o` does not write over a file.
- No GPU is needed: `gloo` on a CPU does.

## What it does not see

- **A kernel that computes something wrong.** The log has the operations and not their results.
- **What did not run:** other branches, other sizes, other numbers of ranks.
- **Backward passes.** Only inference has been tried, and not with NCCL.
- **A mistake in the model.** Then a right program is `different`, or a program with the same mistake `matches`.

More: [the options, the answers and the log](commands/follow.md), [status and limits](status.md#following-a-pytorch-program).
