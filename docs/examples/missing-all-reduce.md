# A missing all_reduce

Each of two processes has half of the weights, and adds up only its own half. Nobody adds up the two parts:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

With `reduce=False` nothing fails. The shapes are right, and both processes have a result, but a wrong one.

## Find it

The model of this layer is that of [A PyTorch module](pytorch-module.md), with `ffn` divided over two chips. A few lines save its plan:

```python
from pytorch_module import placement

from moonlet.placement import compile

if __name__ == "__main__":
    plan = compile(placement)
    plan.save("plan.system.moonlet")
    plan.show("missing.html")
```

The PyTorch program ran inside of a [`Log`](../pytorch/record.md), which wrote down what each process did. The logs are in the repository, so you need no PyTorch here. `moonlet follow` compares them with the plan:

```console
$ cp crates/frontend/python/examples/pytorch_module.py .
$ cp crates/frontend/python/examples/missing_sum.py .
$ python missing_sum.py
$ moonlet follow plan.system.moonlet examples/llama-mlp/logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

- **`rank 0 1`** are the two processes. Both have the mistake.
- **`distributed.py:34`** is the line of the program that calls `mlp`, whose result this is.
- **`mlp.p`** is a part of the sum `mlp`.
- **`nvswitch:ar1`** is a step of the plan: the first `all_reduce` over the link `nvswitch`. No rank did it.

## Why the plan has it

`ffn` is divided, and the last product sums over it. So each chip has only a part of the sum:

<!-- page: missing.html at step 5 -->

- **step 5**: a `matmul` makes `mlp.p`. This is what the program returned.
- **step 6**: the `all_reduce` that no rank did. A click on `mlp` says why it is there.

## The right program

With `reduce=True`, and with the whole weights to compare the pieces of each rank:

```console
$ moonlet follow plan.system.moonlet examples/llama-mlp/logs/right --inputs examples/llama-mlp/inputs
matches
```

The logs [as a page](../pytorch.md#what-happens) show what each rank did, without a plan. The way from your own code to this answer is in [Check a PyTorch layer, step by step](../pytorch.md).
