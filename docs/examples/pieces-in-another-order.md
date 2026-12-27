# Pieces in another order

A weight of two stacked matrices, `[two, f, d]`, is divided over two chips along `f`, and gathered before it is used. One side turns its axes before it sends, and the other side does not know this:

```python
def wrong(x, w):
    return product(x, w, w.movedim(1, 0))


def fixed(x, w):
    return product(x, w, w)


def product(x, w, sent):
    got = torch.empty(2 * w.numel())
    dist.all_gather_into_tensor(got, sent.flatten())
    whole = torch.cat([part.view(w.shape) for part in got.chunk(2)], dim=1)
    return whole @ x.t()
```

A collective moves numbers and knows no axes. There are as many as expected, so nothing fails, and the rows of the weight are mixed up.

## Find it

`"w ->": "whole"` says that each chip gathers all of `w` before the product:

```python
def layer[tok, d, two, f](x: {tok, d}, w: {two, f, d}) -> {two, f, tok}:
    return dot(w, x, over=d)


model = Model(layer, {"tok": 5, "d": 3, "two": 2, "f": 8})
chips = Topology("chip").group("node", 2, "nvlink")
plan = Placement(model, chips, {"chip": "f", "w ->": "whole"}).compile()
```

`plan.follow` compares the [recording](../pytorch/record.md) of a run of `wrong` with the plan, and prints:

<!-- run:
cp -r examples/pytorch-bugs/order my-order && cd my-order
python plan.py run/wrong
-->
```console
different
  rank 0 1, layer.py:19: the result at record.py:25 is `layer` with its cells in another order
```

and for the recording of `fixed`:

<!-- run: python plan.py run/fixed -->
```console
matches
```

**The reason is right, and the line is not that of the mistake.** Each operation is one that the plan could have, and only the result shows that the cells stand elsewhere. So `layer.py:19` is named, the last line that made the result, and not the `movedim` before it. To find it, look at what is done around the exchange.

## What the plan does

<!-- page: order.html at step 1 -->

- **step 1**: an `all_gather` gives each chip all of `w`, joined along the axis f.
- **step 2**: a `matmul` with the whole weight.

## The report

[torchtitan#6258](https://github.com/pytorch/torchtitan/issues/6258) is about weights in a small number format, whose stacked parts came back in another order. It was [fixed](https://github.com/pytorch/torchtitan/pull/6259) on 2026-11-20.

The code here is small and new, and not code of that library: no number format, and an exchange written by hand.

Try it: `cd examples/pytorch-bugs/order && python plan.py run/wrong`, [the whole file](../../examples/pytorch-bugs/order/plan.py)
