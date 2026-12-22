# moonlet

The IR of [Moonlet](../../README.md): the text that says which device has which part of every value. This crate has its types, a strict parser, the printer, topologies, and the verifier. It does not run anything.

```rust
use moonlet::{System, verify::verify_system};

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
let report = verify_system(&system).unwrap();
// each chip has only a piece of y, but the line says that it has all of it
assert!(report.violations[0].to_string().contains("the output must be {tok:8/chip} f64"));
```

- What the notation means: [Reading the IR](../../docs/reading-the-ir.md). The rules: [SPEC](../../SPEC.md).
- A larger example: [Using the library](../../docs/extending.md#using-the-library). New instructions: [Extending](../../docs/extending.md#an-instruction).
