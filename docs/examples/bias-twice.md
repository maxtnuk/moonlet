# A bias that is added twice

Two chips each have half of `W`, so each gets a part of the product. The bias is added to each part, and then the parts are added up:

```python
def wrong(x, W, b):
    y = x @ W + b  # layer.py:7
    dist.all_reduce(y)
    return y
```

The shapes are right, and PyTorch gives no error. Every number is too large by `b`. With four chips it would be too large by three times `b`.

## Find it

You say what the layer computes, and that `h` is divided over the chips. Nothing here is about parts of a sum:

```python
def layer[tok, h, c](x: {tok, h}, W: {h, c}, b: {c}) -> {tok, c}:
    return dot(x, W, over=h) + b


model = Model(layer, {"tok": 5, "h": 8, "c": 3})
chips = Topology("chip").group("node", 2, "nvlink")
plan = Placement(model, chips, {"chip": "h"}).compile()
```

Each version ran once on two processes, inside of a [`Recorder`](../pytorch/record.md). `plan.follow` compares the recording of `wrong` with the plan, and prints:

<!-- run:
cp -r examples/pytorch-bugs/bias my-bias && cd my-bias
python plan.py run/wrong
-->
```console
different
  rank 0 1, layer.py:7: `add` of `dot.p` and `b`, before the ranks added up their parts
    note: the `all_reduce` in layer.py:8 adds `b` 2 times
  rank 0 1, record.py:25: it shows in the result: cell [4, 0] of `layer` is 2.2617, and 6.1211 in the plan, for random inputs that follow makes
  help: add `b` after the `all_reduce` in layer.py:8
```

- **`layer.py:7`** is the line of the mistake.
- **`dot.p`** is a part of the sum `dot`, before the `all_reduce`.
- **`it shows in the result`** is the evidence: with random numbers on both sides, a cell of the result differs. `record.py:25` is where the layer is called.
- **`help`** says what to change.

## The right program

```python
def fixed(x, W, b):
    y = x @ W
    dist.all_reduce(y)
    return y + b
```

For its recording, `plan.follow` prints:

<!-- run: python plan.py run/fixed -->
```console
matches
```

The plan has the same order. You did not write it: a part of a sum and a whole value cannot be added, so the `all_reduce` has to come before.

<!-- page: bias.html at step 2 -->

- **step 1**: a `matmul` makes `dot.p` on each chip, on the page `dot` with *value 1 of 2 parts*.
- **step 2**: an `all_reduce` adds the two parts.
- **step 3**: an `add` of `b`, once.

## The report

[pytorch#172485](https://github.com/pytorch/pytorch/issues/172485) describes this for a number that is added to a `DTensor` whose pieces are parts of a sum. The issue was open on 2026-12-25.

The code here is small and new. It is not code of that library, and shows the kind of mistake only.

[All four mistakes](../examples.md) can be recorded again with [`record.py`](../../examples/pytorch-bugs/record.py).

Try it: `cd examples/pytorch-bugs/bias && python plan.py run/wrong`, [the whole file](../../examples/pytorch-bugs/bias/plan.py)
