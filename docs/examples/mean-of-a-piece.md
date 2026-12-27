# A mean without the other ranks

Label smoothing needs the mean over the whole vocabulary. Each of two chips has half of it, and takes the mean of its own half:

```python
def wrong(log_probs):
    return log_probs.mean(dim=-1)  # layer.py:7
```

Each chip then goes on with another number, and nobody notices: there is no exchange that could fail.

## Find it

`vocab` is divided over the chips, and the model says that the mean is over all of it:

```python
def mean[tok, vocab](log_probs: {tok, vocab}, vocab_size: int) -> {tok}:
    return sum(log_probs, over=vocab) / vocab_size


model = Model(mean, {"tok": 4, "vocab": 6}, vocab_size=6)
chips = Topology("chip").group("node", 2, "nvlink")
plan = Placement(model, chips, {"chip": "vocab"}).compile()
```

`plan.follow` compares the [recording](../pytorch/record.md) of a run of `wrong` with the plan, and prints:

<!-- run:
cp -r examples/pytorch-bugs/mean my-mean && cd my-mean
python plan.py run/wrong
-->
```console
different
  rank 0 1, layer.py:7: `sum.p` is multiplied by 0.3333333333333333, and by 0.16666666666666666 in the plan
    note: the result `mean` at record.py:25 comes from this
  rank 0 1: never does `nvlink:ar1`: `all_reduce` of `sum.p`
```

There are two reasons, and both are right:

- **The factor.** `layer.py:7` divides by 3, the cells of one chip, and the plan by 6.
- **The exchange.** `nvlink:ar1` is the `all_reduce` of the plan. No rank did it.

## The right program

```python
def fixed(log_probs):
    total = log_probs.sum(dim=-1)
    dist.all_reduce(total)
    return total / (log_probs.shape[-1] * dist.get_world_size())
```

For its recording, `plan.follow` prints:

<!-- run: python plan.py run/fixed -->
```console
matches
```

<!-- page: mean.html at step 2 -->

- **step 1**: a `sum` over the half of each chip makes a part of `sum`.
- **step 2**: the `all_reduce` that was missing.
- **step 3**: a `scale` of the whole `sum`.

## The report

This is the first finding of [Megatron-LM#7452](https://github.com/NVIDIA/Megatron-LM/issues/7452). On 2026-12-25 the issue was open, and so was [the pull request for this finding](https://github.com/NVIDIA/Megatron-LM/pull/9040).

The code here is small and new. It is not code of that library: it has only the mean, and not the loss around it.

Another sum that nobody did, in a layer with three weights: [A missing all_reduce](missing-all-reduce.md).

Try it: `cd examples/pytorch-bugs/mean && python plan.py run/wrong`, [the whole file](../../examples/pytorch-bugs/mean/plan.py)
