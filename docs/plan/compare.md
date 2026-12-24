# Compare placements

Two placements of one model differ in time, memory and communication. `moonlet show --html` puts their plans on one page. It compiles the folder once for each `--place`:

```console
$ moonlet show examples/llama-mlp --topo two-chips --place one-chip --place two-chips --html both.html
examples/llama-mlp: model mlp, topology two-chips, placement one-chip
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
both.html: open it in a browser
```

<!-- page: both.html at step 6 -->

- **step 1**: `chip:m1` reads all of `gate` in the first plan, where both chips do all of the work. In the second one, each chip reads its half.
- **step 6**: `nvswitch:ar1` is what the second plan has to do for that.

With `--constants <file>`, it also has [estimated times](page.md#when). Plans that are written already work too:

```bash
moonlet show a.system.moonlet b.system.moonlet --html both.html --constants my.constants
```

## What the page shows

- **A table**: the lines that only one placement has, how long each plan takes, how much of the time its devices compute and wait, what they send, and the most that one of them holds.
- **The times** below each other, from the same 0 and on the same scale. A dotted line says how much sooner a plan is done.
- **What every device has** in each plan, at the same moment. `Play`, `Step` and the keys move all of them.

A click on a value also marks the values of the same name in the other plans.

Several `--topo` compare topologies. With as many `--place`, the first goes with the first.

## What the devices wait for

This is on the page of a single plan too. It needs the estimate with overlap: in a measured run, the start of a line also has the time of the program itself in it.

| Looks like | Means |
|---|---|
| a gap with stripes | the device computes nothing, although it still has something to compute |
| a frame around a communication, with stripes under a part of it | a device waited for that part; the rest was [hidden behind computing](../cost/overlap.md) |

Below the times is how long the devices wait, with the longest gaps. A click on one of them, or on a gap, says why: which line comes next, what it waits for, and what happened until then. That can be communication, or another device that computes first.

## Limits

- All plans must read the same tensors and return the same, with the same sizes. Whether they compute the same, [`moonlet same`](../commands/same.md) tells.
- Values are matched by their names, and nothing else.
- `--times` is for a page with one plan.
