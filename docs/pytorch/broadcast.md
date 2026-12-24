# One rank reads the inputs

Many programs read a batch on rank 0 and hand it to the others:

```text
x = load() if rank == 0 else torch.empty(8, 4)
dist.broadcast(x, 0)
```

No plan has a `broadcast`: in a plan, every device loads `x` by itself. After the call every rank has just that, so the answer is still `matches`, with a note:

```text
matches
  note: broadcast of x, which every device loads in the system
```

The ranks that did not read `x` need not name it in the log. A result that all ranks have can be broadcast once more in the same way.

What counts is the value of the root:

- **What the others had there is gone,** also if it was wrong. If they go on with a copy from before, that is what they have.
- **If the root has something else than the plan,** so have all of them, and the answer is as if each had computed it.
- **Name the input before the `broadcast`,** on the rank that has it. A name on another rank says that it has these cells already, and [`--inputs`](weights.md) compares them.

This does not become `matches`:

- a `broadcast` in the place of another exchange, such as one from each rank for an `all_gather`;
- an input that the plan divides: rank 0 reads all of it, and each rank cuts its piece after the `broadcast`;
- a `broadcast` of a part of a tensor, such as `x[:4]`;
- `reduce`, `gather` and `scatter`, after which not all ranks have the same.

The answer is then mostly `unclear`, and [says which call it is](unclear.md). Other changes that are understood are in [Exchanges and their order](exchanges.md#an-exchange-of-another-kind).
