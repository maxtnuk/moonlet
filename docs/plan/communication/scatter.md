# scatter: one device gives each a piece

Chip 0 reads all of `x`, and gives each chip its rows:

```console
$ sed -n '/^program/,$p' examples/scatter-4-chips.system.moonlet
program
  chip:ld1: load x.w ← ext → x.w : {tok:8, hidden:8} f32 @chip:0
  nvswitch:sc1: scatter x.w group=chip root=0 axis=tok order=[0 1 2 3] → x : {tok:8/chip, hidden:8} f32  after(chip:ld1)
  chip:e1: silu x[tok/chip, hidden] → y : {tok:8/chip, hidden:8} f32  after(nvswitch:sc1)
  return y
$ python -c '
> from pathlib import Path
> from moonlet.model import Plan
> Plan.of(Path("examples/scatter-4-chips.system.moonlet")).show("scatter.html")'
```

<!-- page: scatter.html -->

- **step 1**: only chip 0 has `x.w`, all 8 rows. `nvswitch:sc1` cuts them along `axis=tok`, and two rows arrive on each chip.
- **step 2**: each chip computes `silu` of its own piece, `tok:8/chip`.

It is the opposite of [`all_gather`](all-gather.md), but with one device that has everything. As with [`broadcast`](broadcast.md), the compiler never writes this line, and a plan with it can be drawn and [estimated](../../cost.md), but not run. In a compiled plan, every device loads its own piece.
