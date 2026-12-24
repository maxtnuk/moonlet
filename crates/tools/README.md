# moonlet-tools

The command `moonlet`. It checks IR files, makes them from a model, and runs them on this computer.

```bash
cargo install --locked --path crates/tools   # in the folder of the repository
```

```console
$ moonlet check examples/matmul-2-chips-broken.system.moonlet | sed '$d'
examples/matmul-2-chips-broken.system.moonlet: 4 instructions, 2 violations, 0 notes
  violation OP2  chip:m1 (line 8): matmul: the output must be {tok:8, ffn:16} f64 +chip, found {tok:8, ffn:16} f64 ^
  violation AR1  nvswitch:ar1 (line 9): the input must have +chip, the partial sum to reduce: {tok:8, ffn:16} f64
```

`moonlet` lists all commands, and `moonlet <command> --help` says how to call one.

- From a model to a result: [Getting started](../../docs/getting-started.md).
- A table of all commands: [Tools reference](../../docs/tools-reference.md#all-commands).
- The files and exact behaviour: [Tools reference](../../docs/tools-reference.md).
- To do the same from Rust, use the other [crates](../../docs/extending.md#the-crates). Nothing should depend on this one.
