# broadcast and scatter: only in plans that you write

The compiler writes neither of these two lines. How to change a plan that it wrote is in [Change a plan by hand](change.md).

## broadcast: one device gives all the same

Chip 0 reads a weight, and gives it to the three others. The program of [this plan](../../examples/broadcast-4-chips.system.moonlet):

<!-- run: sed -n '/^program/,$p' examples/broadcast-4-chips.system.moonlet -->
```console
program
  chip:ld1: load x ← ext → x : {tok:8/chip, hidden:8} f32
  chip:ld2: load w.r ← ext → w.r : {hidden:8} f32 @chip:0
  nvswitch:bc1: broadcast w.r group=chip root=0 → w : {hidden:8} f32 ^  after(chip:ld2)
  chip:e1: mul x[tok/chip, hidden], w[hidden] → y : {tok:8/chip, hidden:8} f32  after(chip:ld1, nvswitch:bc1)
  return y
```

<!-- run:
python -c '
from pathlib import Path
from moonlet.model import Plan
Plan.of(Path("examples/broadcast-4-chips.system.moonlet")).show("broadcast.html")'
-->

<!-- page: broadcast.html -->

- **step 1**: only chip 0, the `root=0`, has `w.r`. `nvswitch:bc1` copies it, and `w` arrives on all four chips. The page calls both `w`: they are one value.
- **step 2**: every chip multiplies its own piece of `x` by the whole `w`.

The compiler never writes this line: in its plans, every device that needs a value [loads it](../running.md). The rules for the state of its result are not decided either, so a plan with it can be drawn and [estimated](../cost.md), but not run. A PyTorch program that hands out its inputs like this [can be compared](../pytorch/broadcast.md) with a plan that loads them.

## scatter: one device gives each a piece

Chip 0 reads all of `x`, and gives each chip its rows. The program of [this plan](../../examples/scatter-4-chips.system.moonlet):

<!-- run: sed -n '/^program/,$p' examples/scatter-4-chips.system.moonlet -->
```console
program
  chip:ld1: load x.w ← ext → x.w : {tok:8, hidden:8} f32 @chip:0
  nvswitch:sc1: scatter x.w group=chip root=0 axis=tok order=[0 1 2 3] → x : {tok:8/chip, hidden:8} f32  after(chip:ld1)
  chip:e1: silu x[tok/chip, hidden] → y : {tok:8/chip, hidden:8} f32  after(nvswitch:sc1)
  return y
```

<!-- run:
python -c '
from pathlib import Path
from moonlet.model import Plan
Plan.of(Path("examples/scatter-4-chips.system.moonlet")).show("scatter.html")'
-->

<!-- page: scatter.html -->

- **step 1**: only chip 0 has `x.w`, all 8 rows, on the page `x` like the pieces. `nvswitch:sc1` cuts them along `axis=tok`, and two rows arrive on each chip.
- **step 2**: each chip computes `silu` of its own piece, `tok:8/chip`.

It is the opposite of [`all_gather`](communication.md#all_gather-put-the-pieces-together), but with one device that has everything. As with [`broadcast`](#broadcast-one-device-gives-all-the-same), the compiler never writes this line, and a plan with it can be drawn and [estimated](../cost.md), but not run. In a compiled plan, every device loads its own piece.
