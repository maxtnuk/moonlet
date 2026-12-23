# moonlet-runtime

Runs the program of one device, line by line. What computes and what communicates are traits, `Backend` and `Transport`, so both can be replaced. A backend with memory of its own implements `Device` instead of `Backend`.

`check_rules` tests a new instruction: it splits small random inputs, computes the pieces alone, and compares with the undivided result.

```rust
use moonlet_runtime::{check_rules, random, Kernels, Outcome, Tensor};

let mut backend = Kernels::new("mine");
let def: moonlet::OpDef = "double x{*} → {*}".parse().unwrap();
moonlet::ops::register(def.clone()).unwrap();
backend.add_fn(def, |_, x| Ok(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().iter().map(|x| 2.0 * x).collect())])).unwrap();

let input = ("{tok:4} f64".parse().unwrap(), random(&[4], 1));
let tried = check_rules(&"double x[tok]".parse().unwrap(), &[input], &backend).unwrap();
assert!(tried.iter().all(|t| t.outcome == Outcome::Same));
```

- The implementations here: [moonlet-cpu](../../backend/cpu/README.md) computes, [moonlet-tcp](../tcp/README.md) communicates.
- Writing your own: [Extending](../../../docs/extending.md#a-backend).
- The process around the program, with options and files: [moonlet-device](../device/README.md).
