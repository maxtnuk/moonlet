# Divide a size that does not come out even

Five tokens over two chips. Nothing special has to be written, because the compiler pads the axis:

```python
def double[tok, h](x: {tok, h}) -> {tok, h}:
    return x * 2


model = Model(double, {"tok": 5, "h": 4})
chips = Topology("chip").group("node", 2, "nvswitch")
```

```python
if __name__ == "__main__":
    plan = Placement(model, chips, {"chip": "tok"}).compile()
    plan.show("uneven.html")
    print(plan.text, end="")
```

The last part of the text of the plan, from `program` on:

<!-- run:
cp crates/frontend/python/examples/uneven.py .
python uneven.py | sed -n '/^program/,$p'
-->
```console
program
  chip:ld1: load x ← ext → x : {tok:5▹6/chip, h:4} f32
  chip:e1: scale x[tok/chip, h] by=2 → double.s : {tok:5▹6/chip, h:4} f32  after(chip:ld1)
  nvswitch:ag1: all_gather double.s group=chip axis=tok order=[0 1] → double.g1 : {tok:5▹6, h:4} f32 ^  after(chip:e1)
  chip:tr1: trim double.g1 axis=tok → double : {tok:5, h:4} f32 ^  after(nvswitch:ag1)
  return double
```

<!-- page: uneven.html -->
![Chip 0 loads three of the five rows, and chip 1 loads two and adds a row of zeros. all_gather joins the pieces, and trim takes the zeros away.](../images/uneven.svg)

- **step 1**: `chip:e1` doubles the rows. The row of zeros is the crossed part of `x`, and only chip 1 has it.
- **step 2**: `nvswitch:ag1` joins the pieces, with the padding.
- **step 3**: `chip:tr1` takes it away, and `double` has five rows.

- **`5▹6`** means 5 rows, padded to 6, and `/chip` that the chips divide them.
- **`^`** after a type means that every chip has the whole value, and `after(…)` names the lines that have to be done before.

`print(plan)` says it without the marks, in its second line:

<!-- run: python -c 'from uneven import *; print(Placement(model, chips, {"chip": "tok"}).compile())' | sed -n 2p -->
```console
  each has   x: tok at most 3 of 5, h 4, f32
```

## What is padded

- **Every piece has the same size.** `ffn:32` over 3 chips is padded with zeros to 33: `ffn:32▹33/chip`. A weight is divided in the same way. Layers are never padded.
- **The zeros are not in the file.** Every device loads only the rows of its own piece: chip 0 the rows 0 to 2, and chip 1 the rows 3 and 4. A returned value loses its padding at the end, with `trim`.
- **A sum over a padded axis is right,** because every backend leaves 0 in the padded cells of every result ([SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state)). `check_rules` tests a new instruction for that.
- **If a piece has only padding,** there is [a warning](mistakes.md#what-works-but-was-probably-not-meant).
- **An axis with only an upper bound** is always padded if it is divided: `tok:..4096▹×8/chip`, to a multiple of 8. [Leave a size open](../models/open-sizes.md) has more about it.

A PyTorch program can pad its pieces, or not: [Pieces of several sizes](../pytorch/padding.md).

Try it: `python crates/frontend/python/examples/uneven.py`, [the whole file](../../crates/frontend/python/examples/uneven.py)
