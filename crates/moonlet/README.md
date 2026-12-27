# moonlet

The IR of [Moonlet](../../README.md): the text that says which device has which part of every value. This crate has its types, a strict parser, the printer, topologies, and the verifier. It does not run anything.

```rust
use moonlet::System;

let text = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8/chip} f64
  chip:e1: silu x[tok/chip] → y : {tok:8} f64 ^  after(chip:ld1)
  return y
";
let system = System::parse("example.system.moonlet", text).unwrap();
let report = system.verify().unwrap();
// each chip has only a piece of y, but the line says that it has all of it
assert!(report.violations[0].to_string().contains("`silu` of these inputs gives `{tok:8/chip} f64`, but the line says `{tok:8} f64 ^`"));
```

- What the notation means: [Read a plan](../../docs/plan.md). The rules: [SPEC](../../docs/spec.md).
- New instructions: [Add an instruction](../../docs/extending/instruction.md).

## Read and check plans in a program

```toml
[dependencies]
moonlet = { path = "<the repository>/crates/moonlet" }
```

[`inspect.rs`](examples/inspect.rs) reads a plan, checks it, and prints what each binary does:

```console
$ cargo run -q -p moonlet --example inspect -- examples/matmul-2-chips.system.moonlet
chip: load makes x : {tok:8, hidden:4/chip} f64
chip: load makes W : {hidden:4/chip, ffn:16} f64
chip: matmul makes y.p : {tok:8, ffn:16} f64 +chip
nvswitch: all_reduce makes y : {tok:8, ffn:16} f64 ^
returns y, 0 violations
```

To generate IR, build the types and print them; `System::new` puts the instructions in canonical order. `Op::infer_result` gives the output state of an instruction from the types of its inputs. `cargo doc --open` shows the full API.
