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

- From a text to its result: [`from-text.rs`](../../../examples/reduce-scatter/examples/from-text.rs).
- With an instruction added: [`sort-top-k`](../../../examples/sort-top-k/src/main.rs).
- When to use it: [Different kinds of devices](../../../docs/running.md#different-kinds-of-devices).
- The options, and what happens if a device fails: [Tools reference](../../../docs/tools-reference.md#running-device-programs).
