# Write a placement

A placement says how a model is divided over the devices: which axis goes over which level of the topology. The compiler makes a [plan](plan.md) from it. It does what the placement says, and looks for no better one. If something cannot be compiled yet, it says what, and stops.

The files are in [`crates/compiler/compile/examples`](../crates/compiler/compile/examples):

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
```

Each folder in it has one model, with topologies and placements for it. A placement names the function to place, and what is divided:

```console
$ cat mlp/one-node.place.moonlet
place mlp on G:
  chip: ffn
```

The [model](../crates/compiler/compile/examples/mlp/mlp.logical.moonlet) is written [for one device](models.md), and the [topology](../crates/compiler/compile/examples/mlp/one-node.topo.moonlet) says which devices there are. The line reads: *divide this axis over these devices*. The rest follows from it:

```console
$ moonlet compile mlp --topo one-node --place one-node -o -
mlp: model mlp, topology one-node, placement one-node
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:6} f32 ^
  chip:ld2: load p_up ← ext → p_up : {hidden:6, ffn:16/chip} f32
  chip:ld3: load p_down ← ext → p_down : {ffn:16/chip, hidden:6} f32
  chip:m1: matmul x[tok, hidden], p_up[hidden, ffn/chip] contract=hidden → up : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
  chip:e1: silu up[tok, ffn/chip] → silu : {tok:8, ffn:16/chip} f32  after(chip:m1)
  chip:m2: matmul silu[tok, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p : {tok:8, hidden:6} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce down.p group=chip op=sum order=[0 1] → down : {tok:8, hidden:6} f32 ^  after(chip:m2)
  chip:e2: add x[tok, hidden], down[tok, hidden] → mlp : {tok:8, hidden:6} f32 ^  after(chip:ld1, nvswitch:ar1)
  return mlp
```

[Getting started](getting-started.md#4-the-plan) shows this kind of plan as a page.

`-o -` prints the plan. Without it, the plan goes [into the folder `output`](commands/compile.md#options) in the folder of the model. `--stop-after divide` shows the program one step earlier: for every value, what a device has of it, and which rule says so. This is why there is an `all_reduce`:

```console
$ moonlet compile --stop-after divide mlp --topo one-node --place one-node | grep -A 2 '^  down'
mlp: model mlp, topology one-node, placement one-node
  down : {tok:8, hidden:6} f32 ^
      matmul silu[tok, ffn/chip], p_down[ffn/chip, hidden] contract=ffn
      ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
```

The plan is written only if it [computes what the model says](commands/compile.md#the-result-is-compared-with-the-model).

## What a line can do

| You want to | Write | More |
|---|---|---|
| divide an axis over the chips of a node | `chip: ffn` | this page |
| divide two axes that are in different weights, as `head` and `ffn` | two lines, `chip: head` and `chip: ffn` | [All lines of a placement](placements/lines.md) |
| divide two axes of the same weight | `chip: (hidden:2 · ffn)` | [All lines of a placement](placements/lines.md) |
| divide over nodes and chips, or more levels | `node,chip: ffn`, or a line for each level | [Divide over several levels](placements/levels.md) |
| put each block of layers on another node | `node: layer` | [Put layers on different nodes](placements/pipeline.md) |
| say what becomes of a value in the middle | `a → chip: h`, `k → whole` | [Divide a value again in the middle](placements/again.md) |
| keep the pieces of a result, as for a cache | `chip: k.kv` | [Keep a result divided](placements/divided-results.md) |
| know why the result communicates | `--stop-after divide` | [Rules for the communication](placements/communication.md) |
| know why there are two sums, one after the other | | [Divide over several levels](placements/levels.md) |
| divide 32 entries over 3 chips | `chip: ffn` | [Divide a size that does not come out even](placements/uneven.md) |
| compute an axis in pieces, one after the other | `time: tok:8` | [Compute in pieces](placements/in-pieces.md) |
| have a shorter file for many layers | `--loops` | [Write layers as a loop](placements/loops.md) |
| choose between two placements | | [Compare what two placements send](placements/compare.md) |
