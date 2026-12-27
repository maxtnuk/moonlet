# A sum over the wrong group

Four chips stand in two rows, and `W` is divided over the rows. So the parts of a product have to be added along a column. The function that does this is made once, and kept by its name:

```python
def adder(name, group):
    """Made at the first call, and then kept by its name."""
    return adders.setdefault(name, lambda y: dist.all_reduce(y, group=group))


def wrong(a, W):
    rows, columns = groups()
    adder("sum", rows)
    y = a @ W
    adder("sum", columns)(y)
    return y
```

The second call gets the function of the first one, which adds along the rows. Each group has two ranks, so all shapes are right.

## Find it

`{"row": "h"}` divides `h` over the rows, and both chips of a row have the same piece:

```python
def product[tok, h, c](a: {tok, h}, W: {h, c}) -> {tok, c}:
    return dot(a, W, over=h)


model = Model(product, {"tok": 5, "h": 8, "c": 3})
chips = Topology("chip").group("row", 2, "nvlink").group("grid", 2, "network")
plan = Placement(model, chips, {"row": "h"}).compile()
```

`plan.follow` compares the [recording](../pytorch/record.md) of a run of `wrong` with the plan, and prints:

<!-- run:
cp -r examples/pytorch-bugs/group my-group && cd my-group
python plan.py run/wrong
-->
```console
different
  rank 0 1 2 3, layer.py:10: `all_reduce` of `product.p` over ranks that have the same part of the sum, so it is counted several times
```

The chips of a row have the *same* part of the sum. Adding them counts it twice, and the other part is missing. `layer.py:10` is the line in `adder` that calls PyTorch. Which group it got was decided before, in `wrong`.

## The right program

Each group has a name of its own:

```python
def fixed(a, W):
    rows, columns = groups()
    adder("sum of a row", rows)
    y = a @ W
    adder("sum of a column", columns)(y)
    return y
```

For its recording, `plan.follow` prints:

<!-- run: python plan.py run/fixed -->
```console
matches
```

<!-- page: group.html at step 2 -->

- **step 1**: a `matmul` makes a part of `product`, the same on both chips of a row.
- **step 2**: `network:ar1` adds the parts of the two rows.

## The report

[vllm#70287](https://github.com/vllm-project/vllm/issues/70287) is about an operation that is registered once for a process, and keeps the first group that it was made for. On 2026-12-25 the issue was open, and so was [a pull request for it](https://github.com/vllm-project/vllm/pull/66304).

The code here is small and new, and not code of that library. There, it is a custom operation that uses NCCL. Here, it is a Python function that uses `gloo`.

Try it: `cd examples/pytorch-bugs/group && python plan.py run/wrong`, [the whole file](../../examples/pytorch-bugs/group/plan.py)
