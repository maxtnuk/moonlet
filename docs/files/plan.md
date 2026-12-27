# The text of a plan

A plan is one text file for all devices. This is the one of [Getting started](../getting-started.md):

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
python files.py && cd mlp
cat plan.system.moonlet
-->
```console
topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4} f32 ^
  chip:ld2: load up ← ext → up : {hidden:4, ffn:16/chip} f32
  chip:ld3: load down ← ext → down : {ffn:16/chip, hidden:4} f32
  chip:m1: matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden → wide_dot : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
  chip:e1: silu wide_dot[tok, ffn/chip] → wide : {tok:8, ffn:16/chip} f32  after(chip:m1)
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
  return mlp
```

The topology comes first, so that the file has all that is needed to run it. In the program, every line is for all devices:

| Line | Meaning |
|---|---|
| `chip:ld1: load x ← ext → x : {…} ^` | Every chip reads all of `x` from outside, `ext`. |
| `chip:ld2: load up … {hidden:4, ffn:16/chip}` | Every chip reads its own piece of `up`: 4 × 8 numbers. |
| `chip:m1: matmul … contract=hidden` | The product `x *[hidden] up`, which sums over `hidden`. |
| `chip:e1: silu …` | A function of each cell. |
| `nvswitch:ar1: all_reduce … group=chip op=sum` | The chips of a node add up their parts, over `nvswitch`. |
| `return mlp` | The result. |

- **A name** such as `chip:m1` says who does it, a chip or a link, and which line it is.
- **After the last `→`** stands the value that the line makes, with its type.
- **`after(chip:ld1, chip:ld2)`** are the lines that must be done before.

## The state of a value

The type of a value says which [state](../plan/states.md) it has:

| In the plan | What a chip has |
|---|---|
| `up : {hidden:4, ffn:16/chip} f32` | **a piece:** its part of `ffn` |
| `mlp.p : {tok:8, hidden:4} f32 +chip` | **a part of a sum:** adding over the chips gives the value |
| `mlp : {tok:8, hidden:4} f32 ^` | **the whole value,** the same on every chip |

`moonlet check` compares these with what each line computes. If a plan said `^` where a chip has only a part of the sum, it would be refused. With `^` in place of `+chip` in the line of `chip:m2`:

<!-- run:
sed 's/ +chip / ^ /' plan.system.moonlet > wrong.system.moonlet
moonlet check wrong.system.moonlet | head -3
-->
```console
wrong.system.moonlet: 7 instructions, 2 violations, 0 notes
  violation OP2  chip:m2 (line 11): `matmul` of these inputs gives `{tok:8, hidden:4} f32 +chip`, but the line says `{tok:8, hidden:4} f32 ^`
    help: write `mlp.p : {tok:8, hidden:4} f32 +chip`
```

[More about plans](../advanced/plans.md#all-marks) has all marks that a type can have.
