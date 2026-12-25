# Kinds of communication

What the devices have before and after a line that communicates, each with a small plan to play with:

| Instruction | Before | After | In a compiled plan because of |
|---|---|---|---|
| [`all_reduce`](#all_reduce-add-the-parts-of-a-sum) | each device has a part of a sum | all have the whole sum | a line that divides an axis which is summed over |
| [`all_gather`](#all_gather-put-the-pieces-together) | each has a piece | all have all pieces | a line that divides an axis of the result, or one that somebody needs whole |
| [`all_to_all`](#all_to_all-divide-along-another-axis) | each has a piece along one axis | each has a piece along another axis | a line that [divides a value again](../placements/again.md): `a → chip: h` |
| [`send`](#send-copy-a-value-to-another-node) | one has a value | another one has a copy | a line that gives layers to a level: `node: layer` |
| [`broadcast`](by-hand.md#broadcast-one-device-gives-all-the-same) | one has a value | all have it | nothing, it is only in plans that you write |
| [`scatter`](by-hand.md#scatter-one-device-gives-each-a-piece) | one has all of a value | each has a piece | nothing, it is only in plans that you write |

`switch_reduce` is an `all_reduce` in which the switch adds, and not the devices. Another kind can be [added in Rust](../extending/communication.md).

How long a line takes [depends on the speeds](../cost.md).

## all_reduce: add the parts of a sum

```python
placement = Placement(model, chips, {"chip": "ffn"})
```

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ python -c '
> from small_mlp import compile, placement
> compile(placement).show("all-reduce.html")'
```

<!-- page: all-reduce.html -->

- **step 3**, before: `chip:m2` multiplies and sums over the axis `ffn/chip`, of which each chip has only half. So its `mlp.p` is a part of the sum, drawn as striped sheets.
- **step 4**: `nvswitch:ar1` adds the two parts, and `mlp` arrives on both chips. Both parts have the full shape, so a chip sends as much as if it had all of `mlp.p`.

The reason is `{"chip": "ffn"}` in the placement. Click on `mlp` to see the parts, the sum, and why the line is there. For a sum over several levels, see [Rules for the communication](../placements/communication.md#in-which-order).

## all_gather: put the pieces together

This plan has two levels: the boards divide `tok`, and the cores of a board divide `ffn`:

```python
placement = Placement(model, cores, {"board": "tok", "core": "ffn"})
```

```console
$ cp crates/frontend/python/examples/{small_mlp,four_cores}.py .
$ python -c '
> from four_cores import compile, placement
> compile(placement).show("all-gather.html")'
```

<!-- page: all-gather.html -->

- **step 4**: first `bus:ar1`, an [`all_reduce`](#all_reduce-add-the-parts-of-a-sum) in each board, which gives both cores the sum `mlp.s`. But a board computed only its half of the rows, `tok:8/board`.
- **step 5**: `cable:ag1` joins the halves over the cables between the boards. Each core gives its half to the core in the same place of the other board, and then has all of `mlp`.

The reason is `"board": "tok"`: the result has the axis `tok`, and a result is made whole at the end. [Keep a result divided](../placements/divided-results.md) if you do not need that. In the middle of a plan, it [gathers what an instruction cannot read in pieces](../placements/gathering.md).

## all_to_all: divide along another axis

Each device cuts its rows into one part for each device. In this plan the first `softmax` needs all of `h`, and the second one all of `tok`:

```python
    plan = compile(Placement(model, chips, {"chip": "tok", "a -> chip": "h"}))
```

```console
$ cp crates/frontend/python/examples/again.py .
$ python -c '
> from again import Placement, chips, compile, model
> compile(Placement(model, chips, {"chip": "tok", "a -> chip": "h"})).show("all-to-all.html")'
```

<!-- page: all-to-all.html at step 2 -->

- **step 1**: `chip:e1` makes `a`, on each chip for half of the tokens, `tok:8/chip`.
- **step 2**: `nvswitch:aa1` gives each chip half of the columns, `h:4/chip`, for all tokens. A chip receives 32 bytes.
- **step 3**: `chip:e2` goes along `tok`, of which it has all now.

With an [`all_gather`](#all_gather-put-the-pieces-together), a chip would receive 64 bytes, and use only half. The more devices, the more it saves: of a value of S bytes on k devices, each receives S·(k−1)/k² bytes, and with an `all_gather` S·(k−1)/k.

The reason is the line `"a -> chip": "h"`. The compiler writes an `all_gather` for it if something reads all of `a`, if the model returns `a`, or if pieces of the same axis have to come together over several levels. Then a warning at the line says why, and how many bytes a device receives. Without such a line it [gathers](../placements/gathering.md), and says which line would send less, if it knows one.

## send: copy a value to another node

This plan has a layer on each of two nodes:

```python
    plan = compile(Placement(model, chips, {"node": "layer"}))
```

```console
$ cp crates/frontend/python/examples/pipeline.py .
$ python -c '
> from pipeline import Placement, chips, compile, model
> compile(Placement(model, chips, {"node": "layer"})).show("send.html")'
```

<!-- page: send.html -->

- **step 2**, before: `chip:e2@0` makes the result of layer 0, `step@0`, on the chips of node 0. Node 1 has nothing to do yet.
- **step 3**: `ib:sd1@0` copies it to node 1. Each chip sends to the chip in the same place of the other node, so two copies are on their way at once.
- **step 4**: `chip:e1@1` begins layer 1 with the copy, `step@0.to1`. Node 0 has nothing left to do.

The reason is `{"node": "layer"}`: layer 1 reads what layer 0 has made, and that is only on node 0. More: [Put layers on different nodes](../placements/pipeline.md).
