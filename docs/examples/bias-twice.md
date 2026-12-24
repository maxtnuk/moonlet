# A bias that is added twice

A matrix product is divided over two chips, and each has a part of the sum. If the bias `b` is added before the parts are added up, it counts twice. People [reported this](https://github.com/pytorch/pytorch/issues/172485) for a real library. As a plan, it looks like this:

```console
$ cd examples/reported-bugs/scalar-added-too-often
$ sed -n '/^program/,$p' wrong.system.moonlet
program
  chip:ld1: load x ← ext → x : {tok:4, h:6/chip} f64
  chip:ld2: load W ← ext → W : {h:6/chip, c:3} f64
  chip:ld3: load b ← ext → b : {c:3} f64 ^
  chip:m1: matmul x[tok, h/chip], W[h/chip, c] contract=h → s.p : {tok:4, c:3} f64 +chip  after(chip:ld1, chip:ld2)
  chip:a1: add s.p[tok, c], b[c] → y.p : {tok:4, c:3} f64 +chip  after(chip:ld3, chip:m1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, c:3} f64 ^  after(chip:a1)
  return y
```

The shapes are right, and PyTorch would run it. `moonlet check` does not accept it:

```console
$ moonlet check wrong.system.moonlet | head -2
wrong.system.moonlet: 6 instructions, 1 violations, 0 notes
  violation O3   chip:a1 (line 10): a partial sum must be reduced before it is read: {tok:4, c:3} f64 +chip, {c:3} f64
```

`s.p` is `+chip`, a part of a sum, and `b` is `^`, the same on every chip. The two cannot be added. The right plan adds the parts up first:

```console
$ diff right.system.moonlet wrong.system.moonlet
10,11c10,11
<   nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {tok:4, c:3} f64 ^  after(chip:m1)
<   chip:a1: add s[tok, c], b[c] → y : {tok:4, c:3} f64 ^  after(chip:ld3, nvswitch:ar1)
---
>   chip:a1: add s.p[tok, c], b[c] → y.p : {tok:4, c:3} f64 +chip  after(chip:ld3, chip:m1)
>   nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, c:3} f64 ^  after(chip:a1)
```

- [The state of a value](../plan/states.md) has all marks such as `+chip` and `^`.
- `moonlet compile` puts the `all_reduce` first by itself. The check is for plans that are written or changed by hand, or by another program.
- The wrong plan was written by hand after the report, and is not code of that library. The [other reported mistakes](../../examples/reported-bugs/README.md) include two that this check does not find.
