# moonlet build: an executable for each device

`moonlet build` makes an executable for each device, to take a plan to another runtime. Devices that do the same share one:

```console
$ moonlet build examples/matmul-2-chips.system.moonlet -o built
built: p0
```

## Options

```console
$ moonlet build --help
moonlet build: an executable for each device; those that do the same share one

usage:
  moonlet build <plan or folder of split> [-o <new folder>] [--moonlet <folder>]

  -o <new folder>     where the executables go, with their source
  --moonlet <folder>  the source of Moonlet, if it is not where this program was built from

It needs cargo and the source of Moonlet. moonlet run --built starts the executables.
Without -o, the folder is output/<name of the plan>.built next to the plan. It is replaced when it is made again, but not if somebody changed it.
```

## What is in one

`moonlet run` interprets the programs. `moonlet build` turns each one into Rust source and compiles it. The source is meant to be read: above each piece of code stands its line of the plan, and the computation is written out as loops.

```console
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
$ moonlet run examples/matmul-2-chips.system.moonlet --built built --inputs examples/matmul-2-chips.inputs --results out-built --record recording
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} f64 ^ → out-built/y.npy
$ moonlet run examples/matmul-2-chips.system.moonlet --inputs examples/matmul-2-chips.inputs --results out
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} f64 ^ → out/y.npy
$ cmp out/y.npy out-built/y.npy && echo same
same
$ built/p0 --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone-built
device 1: y → alone-built/y.device1.npy
```

- **An executable is one device.** It takes the options of `moonlet run --device`, without the folder. The device number is one of them, so devices with the same program share an executable.
- **Instructions that compute the same share a function**, such as those of the layers of a model. So a build takes time in proportion to the number of layers.
- **The results have the same bits** as those of the interpreter, because the loops add in the same order.
- **An axis with an upper bound** is a variable in the source, `size_tok`, and one of its 8 pieces has `part_tok_8` entries. So it is built once for all sizes.
- **An executable knows its plan.** If it was built from another one, or for other devices, it stops with an error.
- **Building needs `cargo` and the source of Moonlet**, because Moonlet is not on crates.io. [Where it is looked for](#details). Set `CARGO_TARGET_DIR` to keep the compiled libraries, so that later builds are quicker.
- **The same instructions as for the interpreter** can be built. Others are listed before anything is compiled.

## Details

An executable can be called by itself:

```text
<executable> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>] [--source <fingerprint>]
<executable> --inputs <folder> --results <folder> --device <number> --replay <recording> [--source <fingerprint>]
```

An executable is a [device](run.md): inputs, results, failures and recordings are the same, and so are the bits. Built and interpreted devices can take part in one run.

- **What is written.** An executable for every `<name>.prog`, and `rust-source`, a cargo package with one source file per program. Instructions that cannot be built, such as a [loop over pieces or with a value for each token](../running/memories.md#loops-over-pieces-and-tokens), are listed, and then nothing is written. If cargo fails, `rust-source` stays, to be looked at.
- **The source.** Each instruction is preceded by its line, and computation is written as loops. What depends on the device is a `match` over the devices that run the program.
- **Named programs** ([SPEC 1.4](../../SPEC.md#14-several-programs-in-one-file-provisional)). The programs of all kinds of devices are built, also of a kind that gets a `--device-program` later.
- **Upper bounds** ([SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts)). The size is found when the executable starts, as in `moonlet run`. An instruction that somebody else adds with `moonlet_codegen::Emitters` cannot have such an axis.
- **What it checks.** An executable refuses a device number that does not run its program, and with `--source` another fingerprint than its own. It does not read the folder of the programs.
- **Finding Moonlet.** The source is linked with the crate `moonlet-device`, in the folder of `--moonlet` or else in the one that the tool was built from.
