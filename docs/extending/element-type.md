# Add an element type

The parser, the verifier, `split` and `check` know an element type such as `bf16` only by its answers to a few questions ([SPEC 3.8](../../SPEC.md#38-element-types)), so a new one is one type with the trait `DType` ([`element_type.rs`](../../crates/moonlet/examples/element_type.rs)):

```rust
/// 4-bit numbers. 8 neighbours share a scale of one byte.
struct Grouped4;

impl DType for Grouped4 {
    fn name(&self) -> &str {
        "grouped4"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 + cells / 8
    }

    fn block_size(&self) -> usize {
        8
    }

    fn supports_addition(&self) -> bool {
        false
    }

    fn precision(&self) -> Precision {
        Precision::Digits(3)
    }
}
```

After `moonlet::dtype::register(Grouped4)`, `W : {hidden:4096, ffn:16384/chip} grouped4(hidden)` can be read, and a split that cuts a group, or a partial sum in this type, is a violation. `Instructions::dtypes_mut` adds it to one table instead, for the functions that end in `_with`.

To compute with it, a device program also has to turn cells into bytes and back. That is the trait `moonlet_runtime::Codec`, and `Kernels::add_codec(Grouped4, Grouped4)` adds it to a backend. What is decoded must stay the same when it is encoded again. A type without a 0 cannot have padded values. A complete one is the example [`nvfp4`](../../examples/nvfp4): 4 bits for a cell, a scale for each 16 cells, and one for the whole value.

The `moonlet` command and the executables of `moonlet build` know only the standard types.
