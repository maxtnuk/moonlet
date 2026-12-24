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
assert!(report.violations[0].to_string().contains("the output must be {tok:8/chip} f64"));
```

- What the notation means: [Read a plan](../../docs/plan.md). The rules: [SPEC](../../SPEC.md).
- A larger example: [Use Moonlet as a library](../../docs/extending/library.md). New instructions: [Add an instruction](../../docs/extending/instruction.md).
