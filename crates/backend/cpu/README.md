# moonlet-cpu

A backend that computes the instructions of the IR on the CPU, as plain loops on one thread. It is written to be read and not to be fast.

```rust
use moonlet_cpu::Cpu;
use moonlet_runtime::{check_rules, Tensor};

// silu on 4 × 6 cells: splitting it over devices changes nothing
let input = ("{tok:4, hidden:6} f64".parse().unwrap(), Tensor::random(&[4, 6], 1));
let tried = check_rules(&"silu x[tok, hidden]".parse().unwrap(), &[input], &Cpu).unwrap();
assert!(tried.iter().all(|t| t.refused.is_none()));
```

`Cpu` has all compute instructions, except `rename` with a range condition. `kernels()` has the same in a table to which you can add others.

- What each instruction computes: [SPEC 3.3](../../../docs/spec.md#33-compute-instructions-input-state--output-state).
- For a new one: [Add an instruction](../../../docs/extending/instruction.md).
- The same loops as Rust source: [moonlet-codegen](../codegen/README.md).
