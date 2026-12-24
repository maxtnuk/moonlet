# all_reduce: add the parts of a sum

Every chip has a part of a sum. After it, every chip has the whole sum:

```console
$ cat examples/small-mlp/split-ffn.place.moonlet
place mlp on G:
  chip: ffn
$ moonlet compile examples/small-mlp --topo two-chips --place split-ffn -o all-reduce.system.moonlet
examples/small-mlp: model mlp, topology two-chips, placement split-ffn
$ moonlet show all-reduce.system.moonlet --html all-reduce.html --from examples/small-mlp --topo two-chips --place split-ffn
examples/small-mlp: model mlp, topology two-chips, placement split-ffn
all-reduce.html: open it in a browser
```

<!-- page: all-reduce.html -->

- **step 3**, before: `chip:m2` multiplies and sums over the axis `ffn/chip`, of which each chip has only half. So its `mlp.p` is a part of the sum. That is what the striped sheets mean.
- **step 4**: `nvswitch:ar1` adds the two parts, and `mlp` arrives on both chips. Both parts have the full shape, so a chip sends as much as if it had all of `mlp.p`.

The reason is the line `chip: ffn` of the placement. Click on `mlp`: its details show the parts, the sum and this line.

What a sum over several levels does is in [Divide over several levels](../../placements/levels.md#one-axis-over-two-levels).
