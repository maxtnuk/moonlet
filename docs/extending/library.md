# Use Moonlet as a library

```toml
[dependencies]
moonlet = { path = "<the repository>/crates/moonlet" }
```

[`inspect.rs`](../../crates/moonlet/examples/inspect.rs) reads a plan, checks it, and prints what each binary does. The main part:

```rust
    let system = System::parse(&path, &text)?;
    …
    for placed in &system.program.instrs {
        let made = &placed.instr.out;
        println!("{}: {} makes {} : {}", placed.binary, placed.instr.op.mnemonic(), made.name, made.ty);
    }
    let report = system.verify()?;
```

```console
$ cargo run -q -p moonlet --example inspect -- examples/matmul-2-chips.system.moonlet
chip: load makes x : {tok:8, hidden:4/chip} f64
chip: load makes W : {hidden:4/chip, ffn:16} f64
chip: matmul makes y.p : {tok:8, ffn:16} f64 +chip
nvswitch: all_reduce makes y : {tok:8, ffn:16} f64 ^
returns y, 0 violations
```

To generate IR, build the types and print them; `System::new` puts the instructions in canonical order. `Op::infer_result` gives the output state of an instruction from the types of its inputs. `cargo doc --open` shows the full API.
