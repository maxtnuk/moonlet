# Check a PyTorch layer, step by step

A layer runs on two processes with `torch.distributed`, and each has half of the weights. It runs, but is it right? `moonlet follow` says so, and names the line if not:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ python plan.py
$ moonlet follow plan.system.moonlet logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

It finds, for example, a sum over the ranks that is missing or done twice, pieces that are joined in the wrong order, and a result that is used before `wait()`. PyTorch gives no error for any of these.

`plan.py` says how the layer is meant to be divided, and is shown below. You need the package for Python and the command `moonlet` ([install](install.md)). The logs of this example are in the repository, so you can try it without PyTorch.

## What you write

This is the layer, in `distributed.py`. Each process, a *rank*, has half of every weight, cut along `ffn`:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

**1. The model** says what the layer computes on one device, with a name for each axis. `dot(x, gate, over=hidden)` is what `F.linear(x, gate)` computes. This is from [`plan.py`](../examples/llama-mlp/plan.py):

```python
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)
```

**2. The devices and the placement.** The sizes are those of the whole layer. `{"chip": "ffn"}` gives each chip a piece of `ffn`, and the first chip is rank 0. `chip` and `nvswitch` are only names:

```python
model = build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "ffn"})
```

`compile(placement)` makes the plan, and `save` writes the file that `moonlet follow` reads:

```python
if __name__ == "__main__":
    plan = compile(placement)
    plan.save("plan.system.moonlet")
    plan.show("plan.html")
```

**3. The log.** Your program runs once, with a `Log` around one call of the layer:

```python
with torch.no_grad(), Log(folder, cells=True) as log:
    y = log.call(mlp, x, gate, up, down, reduce=folder != "logs/no-reduce")
```

The numbers in a tensor are called its *cells* on these pages. `cells=True` also saves those of the inputs.

## What happens

A [plan](plan.md) says which piece of each value a device has, and where the devices communicate. Here that is one `all_reduce` at the end, called `nvswitch:ar1`: each chip has only a part of the last sum. `plan.html` draws it.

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
| 2 | write the devices and the placement as above. For attention, or two axes in one | [Divide attention as PyTorch does](pytorch/attention.md) |
| 3 | write a log of a function or an `nn.Module` | [Record a run](pytorch/record.md) |
| 4 | say which tensor is which input, if the names differ | [Name the inputs and weights](pytorch/names.md) |
| 5 | run `moonlet follow`, and understand what it says | [Read the answer of moonlet follow](pytorch/answers.md) |
| 6 | see whether each rank has the right piece of the weights | [Check the pieces of the weights](pytorch/weights.md) |
| 7 | run it on every change | [Check every change in CI](pytorch/ci.md) |

If an answer sends you further, or a layer has something special: [More about PyTorch](advanced/pytorch.md).

What the check cannot see, such as a wrong kernel or a backward pass, is [on the page about CI](pytorch/ci.md#what-the-check-does-not-see).
