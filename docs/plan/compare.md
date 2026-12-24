# Compare placements

Two placements of one model differ in time, memory and communication. `moonlet show --html` puts their plans on one page. It compiles the folder once for each `--place`:

```console
$ moonlet show examples/llama-mlp --topo two-chips --place one-chip --place two-chips --html both.html
examples/llama-mlp: model mlp, topology two-chips, placement one-chip
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
both.html: open it in a browser
```

With `--constants <file>`, it also has [estimated times](page.md#when). Plans that are written already work too:

```bash
moonlet show a.system.moonlet b.system.moonlet --html both.html --constants my.constants
```

## What the page shows

- **A table**: the lines that only one placement has, how long each plan takes, how much of the time its devices compute, what they send, and the most that one of them holds.
- **The times** below each other, from the same 0 and on the same scale. A dotted line says how much sooner a plan is done.
- **What every device has** in each plan, at the same moment. `Play`, `Step` and the keys move all of them.

A click on a value also marks the values of the same name in the other plans.

Several `--topo` compare topologies. With as many `--place`, the first goes with the first.

## Limits

- All plans must read the same tensors and return the same, with the same sizes. Whether they compute the same, [`moonlet same`](../commands/same.md) tells.
- Values are matched by their names, and nothing else.
- `--times` is for a page with one plan.
