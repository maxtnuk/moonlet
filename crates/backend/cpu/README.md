# moonlet-cpu

Computes the instructions of the IR on the CPU, as plain loops on one thread. It is written to be read and not to be fast.

```rust
use moonlet_cpu::Cpu;
use moonlet_runtime::{check_rules, random, Outcome};

// silu on 4 × 6 cells: splitting it over devices changes nothing
let input = ("{tok:4, hidden:6} f64".parse().unwrap(), random(&[4, 6], 1));
let tried = check_rules(&"silu x[tok, hidden]".parse().unwrap(), &[input], &Cpu).unwrap();
assert!(tried.iter().all(|t| t.outcome == Outcome::Same));
```

`Cpu` has all compute instructions, except `rename` with a range condition. `kernels()` has the same in a table to which you can add others.

- What each instruction computes: [SPEC 3.3](../../../SPEC.md#33-compute-instructions-input-state--output-state).
- Adding one: [An instruction](../../../docs/extending.md#an-instruction).
- The same loops as Rust source: [moonlet-codegen](../codegen/README.md).
