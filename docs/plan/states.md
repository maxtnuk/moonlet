# A piece, a part of a sum, or the whole

On several devices, "the value `mlp`" can mean different things. A chip can have:

| What a chip has | In the picture | Its name |
|---|---|---|
| **a piece** of the value | a filled part, and the rest is empty | often ends in `.s` |
| **a part of a sum:** adding over the chips gives the value | striped sheets, one behind the other | often ends in `.p` |
| **the whole value,** the same on every chip | all is filled | sometimes ends in `.whole1` |

With several levels, a value has a state for each. On [four cores](../placements/levels.md), each board can have a piece, and both cores of a board the same one.

## From one state to another

Only communication makes a value whole again:

![all_gather joins the pieces of two chips, all_reduce adds their parts of a sum, and send copies a value from node 0 to node 1. Green is a whole value, stripes are a part of a sum.](../images/states.svg)

| A chip has | What the plan does | Then it has |
|---|---|---|
| a piece | `all_gather` | the whole value |
| a part of a sum | `all_reduce` | the whole value |
| nothing, and another node has the value | `send` | a copy |

The other way needs none: a chip that has the whole value just keeps its piece. The last row is only in plans that [put layers on different nodes](../placements/pipeline.md).

The model of [Getting started](../getting-started.md) with `hidden` divided has the first two:

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ sed 's/"chip": "ffn"/"chip": "hidden"/; s/mlp.html/states.html/' small_mlp.py > states.py
$ python states.py
(8, 4) True
```

<!-- page: states.html at step 2 -->

- **step 1**: the first product sums over the divided axis, and makes `wide_dot.p`, a part of a sum.
- **step 2**: an `all_reduce` adds the parts: `wide_dot` is whole.
- **step 4**: the second product makes `mlp.s`, on each chip a piece.
- **step 5**: an `all_gather` joins the pieces: `mlp` is whole.

Click on a value to see which chip has what before and after.

## Why this matters

`mlp.p` and `mlp` have the same shape. A program in PyTorch does not notice the difference: a forgotten `all_reduce` gives no error, only wrong numbers. In a plan, every value has its state written next to it, and Moonlet refuses a step that does not fit.

[How a state is written](../files/plan.md#the-state-of-a-value) is on the page about the text of a plan.
