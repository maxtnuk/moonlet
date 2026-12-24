# moonlet-device

The process of one device: it reads the options, meets the other devices, runs the program, and writes its piece of the result. The command `moonlet run`, the executables of `moonlet build` and your own device programs all use it.

This is a whole program for a new kind of device. Put your instructions, or your own `Backend`, in the place of the empty table:

```rust,no_run
fn main() -> std::process::ExitCode {
    let backend = moonlet_runtime::Kernels::new("mine");
    moonlet_device::interpret(&backend)
}
```

```bash
moonlet run parts --inputs inputs --results out --device-program chip=./my-device
```

Without `--device` the program runs all devices of a system itself, as `moonlet run` does: `./my-device run parts --inputs inputs --results out`. To do that from Rust and get the result, call `Parts::run_all`.

## Devices that stay

`Parts::start` starts the devices once. They wait for `run`, which can be called for every token. Weights and caches stay on the devices:

```rust,no_run
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let (weights, tokens): (std::collections::BTreeMap<String, moonlet_runtime::Tensor>, Vec<std::collections::BTreeMap<String, moonlet_runtime::Tensor>>) = Default::default();
# let backend = moonlet_runtime::Kernels::new("mine");
use moonlet_device::{read_folder, Parts, Start};
use std::time::Duration;

let parts = Parts::read("parts", &read_folder("parts")?)?;
let carry = parts.carried(); // the result kc.new is the next kc
let mut all = parts.start("parts", &backend, |_| Start::Myself(vec![]), weights, carry, Duration::from_secs(30))?;
for inputs in &tokens {
    let results = all.run(inputs)?;
}
let kc = all.read("kc")?;
# Ok(())
# }
```

- The first values of the caches are given at the start, with the weights. A cache has to be divided like its input: [keep the result divided](../../compiler/compile/README.md#results-that-stay-divided).
- A wrong input is an error, and the devices go on. If a device fails, all are stopped, and the caches are lost.
- No device outlives the program that started it, however that ends. A device shows a random key, so no other program can take its place.
- Executables of `moonlet build` cannot stay yet.
- [From Python](../../frontend/python/README.md#running-it-for-every-token) it is `system.start(…)`.

- From a text to its result: [`from-text.rs`](../../../examples/reduce-scatter/examples/from-text.rs).
- With an instruction added: [`sort-top-k`](../../../examples/sort-top-k/src/main.rs).
- When to use it: [Different kinds of devices](../../../docs/running.md#different-kinds-of-devices).
- The options: [`moonlet run`](../../../docs/commands/run.md). What happens if a device fails: [Devices that run together](../../../docs/running/devices.md).
