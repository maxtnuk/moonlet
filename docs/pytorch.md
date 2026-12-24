# Checking your PyTorch code

A layer runs on two processes with `torch.distributed`, and each has half of the weights. It runs, but is it right? `moonlet follow` says so, and names the line if not:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ moonlet compile two-chips.place.moonlet -o plan.system.moonlet
$ moonlet follow plan.system.moonlet logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

It finds, for example, a sum over the ranks that is missing or done twice, pieces that are joined in the wrong order, and a result that is used before `wait()`. PyTorch gives no error for any of these.

The messages call the plan *the system*.

You need [`moonlet`](install.md). The logs of this example are in the repository, so you can try it without PyTorch.

## What you write

This is the layer, in `distributed.py`. Each rank has half of the `ffn` cells of every weight:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

**1. The model** says what the layer computes on one device, with a name for each axis. `x *[hidden] gate` is a matrix product, a sum over `hidden`. The sizes are those of the whole layer:

```console
$ cat mlp.logical.moonlet
mlp(x : {tok:6, hidden:4}, gate : {ffn:16, hidden}, up : {ffn, hidden}, down : {hidden, ffn}):
  wide = silu(x *[hidden] gate) * (x *[hidden] up)
  y = wide *[ffn] down
  return y
```

**2. The topology** says which devices there are, and **the placement** what is divided over them. `chip: ffn` gives each chip a piece of `ffn`, and the first chip is rank 0. `chip` and `nvswitch` are only names, and `bw` is the speed of the link in GB/s:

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

**3. The log.** Your program runs once, with a `Log` around one call of the layer:

```python
with torch.no_grad(), Log(folder, cells=True) as log:
    y = log.call(mlp, x, gate, up, down, reduce=folder != "logs/no-reduce")
```

## What happens

`moonlet compile` makes a [plan](plan.md) of the model and the placement: which piece of each value a device has, and where the devices communicate. Here that is one `all_reduce`, the row `ar1`:

```console
$ moonlet show plan.system.moonlet
plan.system.moonlet: 2 devices, all do the same

         devices 0 1
load     4 values, 480
compute  5: matmul ×3, silu, mul
ar1      all_reduce mlp  tok:6 hidden:4, 96  among 0 1
return   mlp

in all   nvswitch ×1, gives 96, gets 96
held     736, at e1
```

`moonlet follow` then compares each operation of each rank with the plan. With the `all_reduce`, and with the whole weights in `inputs/` to compare the pieces, the answer is

```console
$ moonlet follow plan.system.moonlet logs/right --inputs inputs
matches
```

## With your own layer

| Step | Page |
|---|---|
| write the model, and see that it computes what the layer does | [A model of your layer](pytorch/model.md) |
| divide attention, or other axes | [Dividing attention](pytorch/attention.md) |
| write a log of a function or an `nn.Module` | [Recording a run](pytorch/record.md) |
| understand what `moonlet follow` says | [The answers](pytorch/answers.md) |
| see whether each rank has the right piece of the weights | [The pieces of the weights](pytorch/weights.md) |
| compare around a function whose inside the model computes in another way | [A function in another form](pytorch/function.md) |
| run it on every change | [In CI](pytorch/ci.md) |

What it cannot see, such as a wrong kernel or a backward pass, is in [In CI](pytorch/ci.md#what-the-check-does-not-see).
