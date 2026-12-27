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

The model of this layer is that of [A PyTorch module](pytorch-module.md), with `ffn` divided over two chips. A few lines make its plan, and compare two runs with it, one with `reduce=False` and one with `reduce=True`:

```python
    plan = placement.compile()
    plan.show("missing.html")
    llama = "examples/llama-mlp"
    print(plan.follow(f"{llama}/run/no-reduce", inputs=f"{llama}/inputs"))
    print(plan.follow(f"{llama}/run/right", inputs=f"{llama}/inputs"))
```

The PyTorch program ran inside of a [`Recorder`](../pytorch/record.md), which wrote down what each process did. These recordings are read here. It prints:

<!-- run:
cp crates/frontend/python/examples/pytorch_module.py .
cp crates/frontend/python/examples/missing_sum.py .
python missing_sum.py
-->
```console
different
  rank 0 1, distributed.py:19: `mlp.p` is only this rank's part of a sum, and distributed.py:34 uses it before an `all_reduce` adds up the parts. The run never does that one, `nvswitch:ar1` in the plan
  help: add up what distributed.py:19 makes with an `all_reduce` over the ranks [0, 1], before distributed.py:34 uses it
matches
```

- **`rank 0 1`** are the two processes. Both have the mistake.
- **`distributed.py:19`** makes `mlp.p`, a part of the sum `mlp`. The `all_reduce` belongs after this line, as the `help` says.
- **`distributed.py:34`** calls `mlp`, and takes this part for the whole result.
- **`nvswitch:ar1`** is a step of the plan: the first `all_reduce` over the link `nvswitch`. No rank did it.

## Why the plan has it

`ffn` is divided, and the last product sums over it. So each chip has only a part of the sum:

<!-- page: missing.html at step 5 -->

- **step 5**: a `matmul` makes `mlp.p`, on the page `mlp` with *value 1 of 2 parts*. This is what the program returned.
- **step 6**: the `all_reduce` that no rank did. A click on `mlp` says why it is there.

## The right program

The last line, `matches`, is about the run with `reduce=True`. `inputs` are [the whole weights](../pytorch/weights.md), to compare the pieces of each rank.

A recording [as a page](../pytorch.md#what-happens) shows what each rank did, without a plan. The way from your own code to this answer is in [Check a PyTorch layer, step by step](../pytorch.md).

Try it: `python crates/frontend/python/examples/missing_sum.py`, [the whole file](../../crates/frontend/python/examples/missing_sum.py)
