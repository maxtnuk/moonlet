# Running

How to run an IR file on this computer, with one process for each device. The example is the product of [Reading the IR](reading-the-ir.md#a-small-file) on two chips.

## One program per device

`moonlet split` writes what each device has to do. Both chips of the example do the same, so there is one program. In a pipeline there are several. `run.plan` says which device runs which.

```console
$ moonlet split examples/matmul-2-chips.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ cat parts/p0.prog
moonlet device program (provisional)
source fnv1a64:07bca1330a6790a1
levels chip × 2

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
$ cat parts/run.plan
moonlet run plan (provisional)
source fnv1a64:07bca1330a6790a1
device 0 chip:0 runs p0
device 1 chip:1 runs p0
```

`moonlet show --text` is the way back. It does not trust the folder: it checks every file against `system.moonlet` and prints the text put together from the programs.

```console
$ moonlet show --text parts | cmp - examples/matmul-2-chips.system.moonlet && echo same
same
```

The files are generated and not meant to be edited. Their format is provisional ([tools reference](tools-reference.md#device-programs)).

## Running the programs

`moonlet run` starts one process per device. Each one reads its own pieces of the inputs, executes its own program, and exchanges values with the others over TCP. No process directs the others: they wait for each other only where the program communicates.

```console
$ moonlet run parts --inputs examples/matmul-2-chips.inputs --results out --record recording
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} f64 ^ → out/y.npy
$ ls out
y.device0.npy
y.device1.npy
y.npy
$ python3 -c "
> import numpy as np
> x, W, y = (np.load(f) for f in ['examples/matmul-2-chips.inputs/x.npy', 'examples/matmul-2-chips.inputs/W.npy', 'out/y.npy'])
> print(y.shape, (y == x @ W).all())"
(8, 16) True
```

- **`moonlet run` and `build` also take the system file itself**, `moonlet run examples/matmul-2-chips.system.moonlet …`. They split it into a temporary folder.
- **Inputs and results are NumPy files** (`.npy`, little-endian, C order). The input folder has one file per loaded value, with the whole value. Its numbers must be ones that the [element type](../SPEC.md#38-element-types) of the value has: for `bf16`, they are rounded before they are saved. NumPy itself computes in `f64`, so for an `f32` value save `x.astype(np.float32)`. `y.device1.npy` is what device 1 returned. `y.npy` is put together from all pieces, and copies that should be equal are compared bit by bit. With `return y, z` there are such files for each of the two.
- **An axis can have an upper bound**, `dim tok: ..4096` in the model. Then the same program runs with inputs of any size from 1 to 4096. Every device reads the size from the heads of the input files, so it needs those files. All inputs with the axis must agree, and devices that found different sizes do not start together.
- **Mistakes are found before anything starts** if possible: files that do not belong together, a missing or wrongly shaped input, an instruction that the backend cannot execute. If a device fails later, the others stop with an error that names it, and no process is left behind.
- **Each device can be started by itself.** `moonlet run` calls the same command that a cluster manager would call, `moonlet run parts --device 1 --join 127.0.0.1:4000 …`. Device 0 listens at that address. `--timeout <seconds>` (30 if not given) says how long to wait until all devices are there.
- **Only this computer.** The connections are neither authenticated nor encrypted, so only loopback addresses are accepted. The [tools reference](tools-reference.md#running-device-programs) has the details.

## One device alone

`--record` stores what every device receives. With that, one device can run again without the others and without a network, and gives the same bits:

```console
$ moonlet run parts --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone
device 1: y → alone/y.device1.npy
$ cmp out/y.device1.npy alone/y.device1.npy && echo same
same
```

## Executables

Until here, `moonlet run` interprets the programs. `moonlet build` turns each program into Rust source and compiles it. The source is meant to be read: above each piece of code stands its line of the IR, and the computation is written out as loops.

```console
$ moonlet build parts -o built
built: p0
$ sed -n '/chip:m1:/,/^$/p; /^fn matmul_1/,/^}/p' built/rust-source/src/p0.rs
    // chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
    v.y_p.set(matmul_1(&v.x, &v.W));
    v.W.clear();
    v.x.clear();

fn matmul_1(in0: &Tensor, in1: &Tensor) -> Tensor {
    let (a, b) = (in0.data(), in1.data());
    let mut y = vec![0.0; 128];
    for i_tok in 0..8 {
        for i_hidden in 0..2 {
            for i_ffn in 0..16 {
                y[i_tok * 16 + i_ffn] += a[i_tok * 2 + i_hidden] * b[i_hidden * 16 + i_ffn];
            }
        }
    }
    Tensor::new(vec![8, 16], y)
}
$ moonlet run parts --built built --inputs examples/matmul-2-chips.inputs --results out-built
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} f64 ^ → out-built/y.npy
$ cmp out/y.npy out-built/y.npy && echo same
same
$ built/p0 --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone-built
device 1: y → alone-built/y.device1.npy
```

- **An executable is one device.** It takes the options of `moonlet run --device`, without the folder. The device number is one of them, so devices with the same program share an executable. Built and interpreted devices can take part in the same run.
- **Instructions that compute the same share a function**, such as those of the layers of a model. So a build takes time in proportion to the number of layers.
- **The results have the same bits** as those of the interpreter, because the loops add in the same order.
- **An axis with an upper bound** is a variable in the source, `size_tok`, and one of its 8 pieces has `part_tok_8` entries. The executable finds the size in the inputs when it starts, so it is built once for all sizes.
- **An executable knows its system.** If it was built from another one, or for other devices, it stops with an error.
- **Building needs `cargo` and the source of Moonlet**, because Moonlet is not on crates.io. It is looked for where `moonlet` itself was built; `--moonlet <folder>` names another place. Set `CARGO_TARGET_DIR` to keep the compiled libraries, so that later builds are quicker.
- **The same instructions as for the interpreter** can be built. Others are listed before anything is compiled.

## Other memories

A value can be in [another memory](reading-the-ir.md) than the default one, as `x.s : {tok:64, h:512/core} f32 in scratch`. The CPU has no such memory. `moonlet run`, `build` and `compare` put the value into ordinary memory and say so once, on the standard error:

```text
note: ordinary memory stands for scratch: the values are right, but sizes are not enforced and times are not real
```

A [device program of your own](extending.md#a-backend-with-memory-of-its-own) can really have several memories.

## Loops over pieces and tokens

A loop that [goes through a value piece by piece](reading-the-ir.md#piece-by-piece), or that `moonlet compile --loops` makes from a [`repeat` with a value for each token](../crates/compiler/compile/README.md#over-tokens), is one line of a device program, with its lines below it. The device does them once for every round:

- **A piece** that a line reads, `x[tok/i]`, is not copied, unless it goes into another memory. What the rounds put together has one place from the start, and the line that makes a piece writes it there if it can.
- **A sum** `+i` is rounded after every round, so its last digits can differ from those of the same sum without a loop.
- **What a round makes for itself** is freed when nobody in the round reads it any more, so a small memory is free again for the next round.

`moonlet run --times` measures such a loop as one line. `moonlet build` refuses it so far. For such a `repeat`, compile without `--loops` to build it.

## Different kinds of devices

**This is provisional: the syntax is a first step and may change.** A file can hold several programs, each for its own group of devices. In [`prep-2-chips.system.moonlet`](../examples/prep-2-chips.system.moonlet) a CPU computes `x = raw · P`, and the two chips use it:

```
program prep on cpu[0]
  …
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} f64 ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip} f64  after(prep/cpu:m1)
  …
```

```console
$ moonlet check examples/prep-2-chips.system.moonlet
examples/prep-2-chips.system.moonlet: 7 instructions, 0 violations, 0 notes
  program prep on cpu[0] sends x (by train/pcie:mv1)
  program train on chip[0..1] sends nothing
{"files": 1, "instrs": 7, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
$ moonlet split examples/prep-2-chips.system.moonlet -o prep-parts
prep-parts: p0.prog p1.prog run.plan system.moonlet
$ grep device prep-parts/run.plan
device 0 chip chip:0 runs p0
device 1 chip chip:1 runs p0
device 2 cpu cpu:0 runs p1
```

`run` and `build` work as before, with one process per device of either kind. The inputs of a program are in a folder with its name, `inputs/prep/raw.npy`.

To execute one kind with something else than the built-in CPU backend, name a program for it. `./my-device` stands for one that you [write yourself](extending.md#a-backend):

```bash
moonlet run prep-parts --inputs inputs --results out --device-program cpu=./my-device
```

- Only programs named with this option are used. Nothing is searched for.
- With `--built`, the devices of that kind are the program named here, and all others are executables. `moonlet build` still builds the programs of all kinds, so an instruction that only another backend knows cannot be in the system.
- So far a value can only be moved from a program that runs on a single device. SPEC [1.4](../SPEC.md#14-several-programs-in-one-file-provisional) and [3.7](../SPEC.md#37-rules-for-several-programs-provisional) list what is refused.
