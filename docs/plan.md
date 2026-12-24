# Read a plan

A plan is what `moonlet compile` writes: one text file, `.system.moonlet`, that says for every device what it computes, which piece of each value it has, and where the devices communicate. The specification calls the language the IR. You can write or change one by hand too. The exact rules are in the [specification](../SPEC.md).

`y = x · W`, a matrix product that sums over the axis `hidden`, which is divided over two chips:

```console
$ cat examples/matmul-2-chips.system.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
```

| Line | Meaning |
|---|---|
| `level chip device` | The things that compute are called `chip`. |
| `level node = chip × 2  nvswitch bw=900` | A node has two chips, joined by `nvswitch` links of 900 GB/s in each direction. |
| `chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64` | Every chip reads its own piece of `x` from outside. `x` has 8 × 4 cells in total. `/chip` means that `hidden` is split over the chips, so each chip holds 8 × 2 cells. |
| `chip:ld2: load W …` | The same for `W`: each chip holds 2 of the 4 rows. |
| `chip:m1: matmul … contract=hidden → y.p : {…} +chip` | Every chip multiplies its pieces and sums over the part of `hidden` that it has. The result has the full shape, but it is only a part of the sum. `+chip` says so: adding over the chips gives the real value. `after(…)` says that both loads must have finished. |
| `nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {…} ^` | The nvswitch links add the parts of the two chips. `^` means that every chip now has the same whole value. |
| `return y` | The result of the program. There can be several: `return y, z`. |

A `load` can also read one entry of an input. `load w[layer:4=0, h] ← ext → w@0` reads layer 0 of the four in `w`, and the rest stays in the file ([SPEC 1.1](../SPEC.md#11-the-symbols-and-instructions-of-a-line)).

## The parts of a line

```text
chip   :  m1  :  matmul x[…], W[…] contract=hidden  →  y.p  :  {tok:8, ffn:16} f64 +chip   after(chip:ld1, chip:ld2)
binary    id     instruction                           name    type: sizes, and state  what it waits for
```

- **Binary**: the part of the machine that does it. This is the device that computes (`chip`) or a kind of link (`nvswitch`, `ib`). The names come from the topology and [can be any](topologies.md#the-names-are-yours).
- **Instruction**: what is done, with the names of its operands and with settings such as `contract=hidden`. A setting can be a number: `rmsnorm x[tok, hidden] over=hidden eps=1e-5` adds 10⁻⁵ to the mean, so that a line of zeros is not divided by 0.
- **Sizes** are those of the whole value, not of the piece on one device.
- **Element type**: how a cell is stored, here `f64`. It is always written, and only the instruction `convert` changes it ([SPEC 3.8](../SPEC.md#38-element-types)).
- **`after`** is the only thing that orders the program. The order of the lines has no meaning. A line that reads a value must wait, directly or through others, for the line that makes it.

## More about plans

| You want to know | Read |
|---|---|
| what `+chip`, `^` or `@node:0` means | [States of a value](plan/states.md) |
| who has which piece, and when, as a picture | [See a plan in a browser](plan/page.md) |
| how two placements differ, and what the devices wait for | [Compare placements](plan/compare.md) |
| what one device does, step by step | [See what each device does](plan/devices.md) |
| why there is an `all_reduce` | [Find out why a line communicates](plan/why.md) |
| whether it fits into the memory | [Memories in a plan](plan/memory.md) |
| how a value is computed in several rounds | [Loops over pieces](plan/loops.md) |
| whether the file is right | [`moonlet check`](commands/check.md) |
