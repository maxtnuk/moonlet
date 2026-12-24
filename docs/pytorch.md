# Check a PyTorch layer, step by step

A layer runs on two processes with `torch.distributed`, and each has half of the weights. It runs, but is it right? `moonlet follow` says so, and names the line if not:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ moonlet compile . --topo two-chips --place two-chips -o plan.system.moonlet
.: model mlp, topology two-chips, placement two-chips
$ moonlet follow plan.system.moonlet logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

It finds, for example, a sum over the ranks that is missing or done twice, pieces that are joined in the wrong order, and a result that is used before `wait()`. PyTorch gives no error for any of these.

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

in all   nvswitch ×1, gives 96, makes 96
held     736, at e1
```

`moonlet follow` then compares each operation of each rank with the plan. This is the run without the `all_reduce`:

![Each torch call in the log has its line in the plan, up to the last one: nothing in the log does the all_reduce. The answer is "different", and names the line of the program.](images/follow.svg)

The run by itself, [without the plan](pytorch/page.md):

```console
$ moonlet show logs/no-reduce --html no-reduce.html
no-reduce.html: open it in a browser
```

<!-- page: no-reduce.html at step 5 -->

At **step 5** each rank makes its result with `aten::mm`, and nothing follows: no rank sends anything.

The page finds nothing wrong, and the question marks say why: these logs do not say which cells of the weights a rank has. The plan does.

With the `all_reduce`, and with the whole weights in `inputs/` to compare the pieces, the answer is

```console
$ moonlet follow plan.system.moonlet logs/right --inputs inputs
matches
```

## With your own layer

In this order:

| | Step | Page |
|---|---|---|
| 1 | write the model, and see that it computes what the layer does | [Write a model of your layer](pytorch/model.md) |
| 2 | write the topology and the placement as above. For attention, or two axes in one | [Divide attention as PyTorch does](pytorch/attention.md) |
| 3 | write a log of a function or an `nn.Module` | [Record a run](pytorch/record.md) |
| 4 | say which tensor is which input, if the names differ | [Name the inputs and weights](pytorch/names.md) |
| 5 | run `moonlet follow`, and understand what it says | [Read the answer of moonlet follow](pytorch/answers.md) |
| 6 | see whether each rank has the right piece of the weights | [Check the pieces of the weights](pytorch/weights.md) |
| 7 | run it on every change | [Check every change in CI](pytorch/ci.md) |

Only if an answer sends you there:

| You want to know | Page |
|---|---|
| which operations are known | [PyTorch operations that are known](pytorch/known.md) |
| what may be sent, and in which order | [Exchanges and their order](pytorch/exchanges.md), and [Inputs that one rank reads](pytorch/broadcast.md) |
| what a rank may do with padding | [Pieces of several sizes](pytorch/padding.md) |
| why an answer is `unclear` | [Reasons for an unclear answer](pytorch/unclear.md) |
| how to compare around a function that the model computes in another way | [Functions in another form](pytorch/function.md) |
| what is in a log | [Format of a PyTorch log](pytorch/log.md) |

What the check cannot see, such as a wrong kernel or a backward pass, is [on the page about CI](pytorch/ci.md#what-the-check-does-not-see).
