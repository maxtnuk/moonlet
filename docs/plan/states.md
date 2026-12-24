# States of a value

On several devices, "the value `y`" can mean four things. Each type in a plan says which one it is:

```text
x   : {tok:8, hidden:4/chip} f32          a piece: this chip has a part of hidden
y.p : {tok:8, ffn:16} f32 +chip           a part of a sum: adding over the chips gives y
y   : {tok:8, ffn:16} f32 ^               the whole value, the same on every device
s   : {tok:8, hidden:4} f32 ^chip @node:0 the whole value, but only on node 0
```

The sizes are always those of the whole value. So a chip has 8 × 2 cells of `x` here, if a node has two chips.

## From one state to another

Only [communication](communication.md) makes a value whole again:

![all_gather joins the pieces of two chips, all_reduce adds their parts of a sum, and send copies a value from node 0 to node 1. Green is a whole value, stripes are a part of a sum.](../images/states.svg)

| A chip has | Instruction | Then it has |
|---|---|---|
| a piece, `hidden:4/chip` | `all_gather` | the whole value |
| a part of a sum, `+chip` | `all_reduce` | the whole value |
| it only on node 0, `@node:0` | `send` | a copy on another node, `@node:1` |

The other way needs none: a device that has the whole value just keeps its piece.

The plan for [eight chips](../placements/levels.md) has all three:

```console
$ moonlet compile examples/levels --topo eight-chips --place eight-chips -o states.system.moonlet
examples/levels: model net, topology eight-chips, placement eight-chips
$ moonlet show states.system.moonlet --html states.html
states.html: open it in a browser
```

<!-- page: states.html at step 4 -->

- **step 4**: `nvswitch:ar1@0` reads `dot@0.p`, a part of a sum over the chips. What arrives is whole within the node.
- **step 6**: `ethernet:sd1@0` copies `mlp@0`, which is only in rack 0, to rack 1.
- **step 12**: `ib:ag1` joins the two halves of `mlp@1`, one from each node.

Click on a value to see which device has what before and after.

## Where a state comes from

A state follows from the instruction and what it reads. `matmul` sums over `hidden`, and each chip has only a part of `hidden`, so the result is a part of a sum:

```text
chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip
```

If the line said `^`, it would be wrong, and `moonlet check` says so. A program in PyTorch does not: the shapes are the same for `+chip` and `^`, so the mistake gives no error, only wrong numbers.

`silu` of a part of a sum is refused too. `silu(a) + silu(b)` is not `silu(a + b)`, so the parts must be added up before.

## All marks

| Mark | Meaning |
|---|---|
| `hidden:4/chip` | divided over the chips |
| `hidden:4/(node·chip)` | divided over both levels. The first one counts most: node 0 has the first half |
| `ffn:16▹18/chip` | 16 entries, padded with zeros to 18, so that 3 chips can divide them |
| `tok:..4096` | at most 4096. The size is found in the inputs when the program starts |
| `tok:..4096▹×8` | the same, padded with zeros to a multiple of 8 |
| `+chip` | a part of a sum over the chips |
| `^` | whole, on every device |
| `^chip` | whole, on every chip of a node |
| `@node:0` | only there in node 0 |

With several levels, a value can have a mark for each: `{tok:8/node, ffn:16} f64 +chip` is divided over the nodes, and within a node it is a part of a sum.

[SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state) has the state that every instruction gives, and what it computes. [SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts) has sizes that are known when the program starts.
