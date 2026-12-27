# moonlet-tools

The command `moonlet`. It checks plans, makes them from a model, and runs them on this computer.

```bash
cargo install --locked --path crates/tools   # in the folder of the repository
```

```console
$ moonlet check examples/matmul-2-chips-broken.system.moonlet | sed '$d'
examples/matmul-2-chips-broken.system.moonlet: 4 instructions, 2 violations, 0 notes
  violation OP2  chip:m1 (line 8): `matmul` of these inputs gives `{tok:8, ffn:16} f64 +chip`, but the line says `{tok:8, ffn:16} f64 ^`
    help: write `y.p : {tok:8, ffn:16} f64 +chip`
  violation AR1  nvswitch:ar1 (line 9): the input must have `+chip`, the partial sum to reduce: `{tok:8, ffn:16} f64`
  1 of these can come from the first
```

`moonlet` lists all commands, and `moonlet <command> --help` says how to call one.

- From a model to a result: [Getting started](../../docs/getting-started.md).
- All commands, with a page for each: [Commands](../../docs/commands.md).
- To do the same from Rust, use the other [crates](../../CONTRIBUTING.md#crates-of-moonlet). Nothing should depend on this one.
