# moonlet-device

The process of one device: it reads the options, meets the other devices, runs the program, and writes its piece of the result. The command `moonlet run`, the executables of `moonlet build` and your own device programs all use it.

This is a whole program for a new kind of device. Put your instructions, or your own `Backend`, in the place of the empty table:

```rust,no_run
fn main() -> std::process::ExitCode {
    let backend = moonlet_runtime::Kernels::new("mine");
    moonlet_device::interpret(&backend)
}
```

- To compute on other hardware: [Write a backend](../../../docs/extending/device.md).
- To use such a program in a run: [Use different kinds of devices](../../../docs/running/kinds.md).
- To run all devices from Rust, once or for every token: the example in [`lib.rs`](src/lib.rs), or `cargo doc -p moonlet-device --open`.
- An example with an instruction added: [`sort-top-k`](../../../examples/sort-top-k/src/main.rs).
