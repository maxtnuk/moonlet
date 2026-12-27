# Use different kinds of devices

> **Provisional:** a file with several programs [may change or go away](../../SPEC-PROVISIONAL.md#2-several-programs-in-one-file).

A file can hold several programs, each for its own group of devices. In [`prep-2-chips.system.moonlet`](../../examples/prep-2-chips.system.moonlet) a CPU computes `x = raw · P`, and the two chips use it:

```
program prep on cpu[0]
  …
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} f64 ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip} f64  after(prep/cpu:m1)
  …
```

`moonlet check` names what each program sends:

<!-- run: moonlet check examples/prep-2-chips.system.moonlet | sed '$d' -->
```console
examples/prep-2-chips.system.moonlet: 7 instructions, 0 violations, 0 notes
  program prep on cpu[0] sends `x` (by train/pcie:mv1)
  program train on chip[0..1] sends nothing
```

`moonlet split` writes the two programs into a folder, with a list of which device runs which:

<!-- run:
moonlet split examples/prep-2-chips.system.moonlet -o prep-parts 2>&1 | diff - <(printf '%s\n' 'prep-parts: devices.txt p0.prog p1.prog system.moonlet')
grep ^device prep-parts/devices.txt
-->
```console
device 0 chip chip:0 runs p0
device 1 chip chip:1 runs p0
device 2 cpu cpu:0 runs p1
```

[The page of the plan](../plan/page.md) shows both programs and what moves between them.

<!-- run: moonlet show examples/prep-2-chips.system.moonlet --html kinds.html 2>&1 | diff - <(printf '%s\n' 'kinds.html: open it in a browser') -->

<!-- page: kinds.html at step 2 -->

The chips wait until `pcie:mv1` has brought `x` at **step 2**, and multiply at **step 3**: `chip:m1`.

`run` and `build` work as before, with one process per device of either kind. The inputs of a program are in a folder with its name, `inputs/prep/raw.npy`.

To execute one kind with something else than the built-in CPU backend, name a program for it. `./my-device` stands for one that you [write yourself](../extending/device.md):

```bash
moonlet run prep-parts --inputs inputs --results out --device-program cpu=./my-device
```

- Only programs named with this option are used. Nothing is searched for.
- `./my-device run prep-parts --inputs inputs --results out` runs all devices of a plan with that program, as `moonlet run` does.
- With `--built`, the devices of that kind are the program named here, and all others are executables. `moonlet build` still builds the programs of all kinds, so an instruction that only another backend knows cannot be in the plan.
- So far a value can only be moved from a program that runs on a single device. [All that is refused](../../SPEC-PROVISIONAL.md#2-several-programs-in-one-file).
