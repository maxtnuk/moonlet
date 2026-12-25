# moonlet-logical

Reads a model, checks its names and axes, and writes it out with one computation per line. A model is functions of tensors whose axes have names, before anyone thinks about devices. [moonlet-compile](../../compiler/compile/README.md) divides it over devices, and [`moonlet run`](../../../docs/running.md) runs the result.

| You want to | Read |
|---|---|
| write a model | [Write a model](../../../docs/models.md), with a page for each kind of task |
| find how an operation is written | [All operations](../../../docs/models/operations.md) |
| write the text from a program | [Write a model from a program](../../../docs/files/model.md#write-it-from-a-program) |

## In Rust

```rust
use moonlet_logical::{flatten, File, Options};

let text = "f(x : {t:8, h:4}, w : {h}):\n  return silu(x) * w\n";
let file = File::parse(text).unwrap();
let (flat, _warnings) = flatten(&file, Options::default()).unwrap();
let f = &flat.functions[0];
assert_eq!(f.steps.len(), 2);
assert_eq!(f.steps[0].outputs[0].to_string(), "silu : {t:8, h:4} f32");
```

With `Options { unroll: true }` all layers are written out one by one.
