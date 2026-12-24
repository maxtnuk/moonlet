# moonlet build

`moonlet build` makes an executable for each device, to take a plan to another runtime. Devices that do the same share one:

```console
$ moonlet build examples/matmul-2-chips.system.moonlet -o built
built: p0
$ moonlet run examples/matmul-2-chips.system.moonlet --built built --inputs examples/matmul-2-chips.inputs --results out
2 devices, one process each: 3178276 3178325
y : {tok:8, ffn:16} f64 ^ → out/y.npy
```

[Build executables](../running/executables.md) shows the source.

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
