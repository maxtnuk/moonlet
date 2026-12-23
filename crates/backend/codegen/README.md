# moonlet-codegen

Turns device programs into Rust source, and builds an executable from each. The source is meant to be read: every piece of code has its line of the IR above it. The command `moonlet build` does this for a folder.

```rust
let system = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8/chip} f64
  chip:e1: silu x[tok/chip] → y : {tok:8/chip} f64  after(chip:ld1)
  return y
";
let files = moonlet_split::split(system).unwrap();
let sources = moonlet_codegen::Sources::of(&files).unwrap();
assert!(sources.programs["p0"].contains("// chip:e1: silu x[tok/chip] → y"));
```

The results have the same bits as those of [moonlet-cpu](../cpu/README.md), because the loops are the same.

The sizes in the source are numbers. If an axis has only an upper bound (`tok:..4096`), they are formulas with the size that the executable finds in its inputs: `size_tok`, and `part_tok_8` for one of 8 pieces.

- How to use the command, with an example of the source: [Executables](../../../docs/running.md#executables).
- What an executable checks, and what is missing: [Tools reference](../../../docs/tools-reference.md#executables).
