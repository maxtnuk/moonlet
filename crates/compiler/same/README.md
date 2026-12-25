# moonlet-same

Checks that a plan computes what its model says. Nothing is run, so the size of the model does not matter. This crate shares no code with the compiler, whose mistakes it is there to find.

This plan keeps all rules, and multiplies the wrong value:

```console
$ moonlet same examples/two-products examples/two-products-wrong.system.moonlet
examples/two-products: model product, topology two-chips, placement two-chips
different
examples/two-products/product.logical.moonlet:6:12: chip:m3: matmul v[tok, b], W[b, c] contract=b is not product of the model: it reads v here and u in the model
  | return u *[b] W
  |          ^
  help: the result does not depend on V, and in the model it does
```

- To compare a plan that you changed: [Check that a plan still computes the same](../../../docs/comparing.md).
- Which plans it can follow: [Which plans count as the same](../../../docs/comparing/forms.md).
- The options of the command: [`moonlet same`](../../../docs/commands/same.md).
- To call it from Rust: the example in [`lib.rs`](src/lib.rs), or `cargo doc -p moonlet-same --open`.
