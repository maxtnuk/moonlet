# Inputs that one rank reads

Many programs read a batch on rank 0 and hand it to the others:

```text
x = load() if rank == 0 else torch.empty(8, 4)
dist.broadcast(x, 0)
```

No plan has a `broadcast`: in a plan, every device loads `x` by itself. After the call every rank has just that, so the answer is still `matches`, with a note:

```text
matches
  note: broadcast of x, which every device loads in the plan
```

The ranks that did not read `x` need not name it in the log. A result that all ranks have can be broadcast once more in the same way.

What counts is the value of the root:

- **What the others had there is gone,** also if it was wrong. If they go on with a copy from before, that is what they have.
- **If the root has something else than the plan,** so have all of them, and the answer is as if each had computed it.
- **Name the input before the `broadcast`,** on the rank that has it. A name on another rank says that it has these cells already, and [`inputs=`](weights.md) compares them.

## Each rank cuts its piece

Rank 0 can also read all of an input that the plan divides:

```text
w = load() if rank == 0 else torch.empty(4, 8)
dist.broadcast(w, 0)
own = w.chunk(2, 1)[rank]
```

In the plan every device loads only its own 4 × 4 cells. The numbers are the same, so this is `matches` too, and the note says what it costs:

```text,wrap
matches
  note: broadcast of w, of which every device loads its piece in the plan. A rank gets 128 bytes, and in the plan it loads 64
```

`dist.scatter`, and `distribute_tensor`, which calls it, hand each rank only its piece. The note then begins with `scatter of w`.

- **A wrong piece is still a mistake.** If a rank cuts the piece of another one or along another axis, or goes on with a buffer from before, the answer is `different` or `unclear`.
- **All cells that rank 0 read are compared** by [`inputs=`](weights.md), also those that it does not keep. Without it the answer has a condition, as always.
- **Cut first, then compute.** If a rank computes with all of `w` and cuts the result, it computes cells that it does not have in the plan. The answer is then at best `looks equal`, unless the plan has all of `w` there too, such as after an `all_gather`.
- **Memory is not checked.** Perhaps the plan divides `w` because it does not fit on one device. Only the note tells you that each rank held all of it.

If every rank reads all of `w` by itself, no `broadcast` is needed: see [A rank that reads a whole weight](weights.md#a-rank-that-reads-a-whole-weight).

## What does not become `matches`

- a `broadcast` in the place of another exchange, such as one from each rank for an `all_gather`;
- a value that was computed first, such as `2 * w`, if the plan does not have it on every rank;
- a `broadcast` of a part of a tensor, such as `x[:4]`;
- `reduce`, `gather`, `scatter_object_list`, and a `scatter` of anything but the pieces of an input.

The answer is then mostly `unclear`, and [says which call it is](unclear.md). Other changes that are understood are in [Other exchanges than in the plan](other-exchanges.md#an-exchange-of-another-kind).
