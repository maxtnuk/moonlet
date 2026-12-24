# Divide a size that does not come out even

Five tokens over two chips. Nothing special has to be written, because the compiler pads the axis:

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
$ cat uneven/uneven.logical.moonlet
double(x : {tok:5, h:4}):
  return x * 2
$ cat uneven/uneven.place.moonlet
place double on G:
  chip: tok
$ moonlet compile uneven -o - | sed -n '/^program/,$p'
uneven: model uneven, topology one-node, placement uneven
program
  chip:ld1: load x ← ext → x : {tok:5, h:4} f32 ^
  chip:pd1: pad x axis=tok 5→6 → x.pd : {tok:5▹6/chip, h:4} f32  after(chip:ld1)
  chip:e1: scale x.pd[tok/chip, h] by=2 → double.s : {tok:5▹6/chip, h:4} f32  after(chip:pd1)
  nvswitch:ag1: all_gather double.s group=chip axis=tok order=[0 1] → double.g1 : {tok:5▹6, h:4} f32 ^  after(chip:e1)
  chip:tr1: trim double.g1 axis=tok → double : {tok:5, h:4} f32 ^  after(nvswitch:ag1)
  return double
```

![A row of zeros makes six rows of five. Chip 0 has three rows, and chip 1 has two and the zeros. all_gather joins the pieces, and trim takes the zeros away.](../images/uneven.svg)

`5▹6` means 5 rows, padded to 6. A weight is divided in the same way.

- `ffn:32` over 3 chips is padded with zeros to 33, so that every piece has the same size: `ffn:32▹33/chip`. If a piece has only padding, there is a warning. Layers are never padded.
- Every device loads the whole axis, pads it and keeps its piece. A returned value loses its padding at the end, with `trim`.
- A padded axis can be summed after any instruction, because every backend leaves 0 in the padded cells of every result ([SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state)). `check_rules` tests a new instruction for that.
- With `dim tok: ..4096`, `tok` has at most 4096 entries. The program is compiled once, and `moonlet run` and executables find the size in the inputs when they start. If such an axis is divided, it is always padded: `tok:..4096▹×8/chip` to a multiple of 8. `moonlet same` for two plans and `moonlet run --times` still need a number ([SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts)).
