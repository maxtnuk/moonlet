# moonlet-runtime

Runs the program of one device, line by line. What computes and what communicates are traits, `Backend` and `Transport`, so both can be replaced. A backend with memory of its own implements `Device` instead of `Backend`.

`Steps` runs a program again and again. A result such as the cache `kc.new` stays in the memory of the device and is the input `kc` of the next run. Nothing is copied. Weights can stay there too. `moonlet run` does not use it yet.

`check_rules` tests a new instruction: it splits small random inputs, computes the pieces alone, and compares with the undivided result.

```rust
use moonlet_runtime::{check_rules, Kernels, Tensor};

let mut backend = Kernels::new("mine");
let def: moonlet::OpDef = "double x{*} → {*}".parse().unwrap();
moonlet::ops::register(def.clone()).unwrap();
backend.add_fn(def, |_, x| Ok(vec![Tensor::new(x[0].shape().to_vec(), x[0].data().iter().map(|x| 2.0 * x).collect())])).unwrap();

let input = ("{tok:4} f64".parse().unwrap(), Tensor::random(&[4], 1));
let tried = check_rules(&"double x[tok]".parse().unwrap(), &[input], &backend).unwrap();
assert!(tried.iter().all(|t| t.refused.is_none()));
```

- The implementations here: [moonlet-cpu](../../backend/cpu/README.md) computes, [moonlet-tcp](../tcp/README.md) communicates.
- Writing your own: [Write a backend](../../../docs/extending/device.md).
- The process around the program, with options and files: [moonlet-device](../device/README.md).

## Write a transport

A *transport* is a way to communicate. It is a crate that implements [`moonlet_runtime::Transport`](src/exchange/transport.rs). It has to have `send`, `recv` and `stop`, and can override the others if it has something faster. A library that does not promise an order of adding belongs in `all_reduce`, which is used for `order=any`; `all_reduce_ordered` keeps the order of the text. With `lanes` it gives a way to communicate for each binary, which do not wait for each other; without that a device cannot [compute while it communicates](../../../docs/commands/run.md#details). In NCCL and MPI this is a communicator for each. The command-line tool always uses `moonlet-tcp`, and there is no option to choose yet.

## Write a device with several memories

This is for a device program of your own. The CPU backend [only imitates memories](../../../docs/running/memories.md).

A topology can give a device more than one memory ([SPEC-PROVISIONAL 5](../../../docs/spec/provisional.md#5-memory)). `Device::memories` of [your backend](../../../docs/extending/device.md) says the names of those besides the default one, and a program with a value in another is refused before it starts. The names are chosen by whoever writes the topology, so a device should get them when it is made: `Single::with("scratch", 512 << 10)`. Then:

- `open` gets a `Share` for every `memory` line of the topology. `Share::bytes` is the size divided by the number of devices that share it, which is what this device may use, and `share.check_fits(used, more)` is an error if a value has no room. Without `memory` lines there are no shares.
- `allocate` is told the memory in `ty.memory`. If it finds no place, the run stops with its error. The verifier has only added up the values (ME4), so this can happen to a program without violations.
- The executor copies whenever a value goes into another memory.
- Whether an instruction may read a memory is for the device to say. [`f32-memory`](../../../examples/f32-memory) computes `matmul`, `mul` and `add` only in its second memory, if it has one, and refuses other programs before they start.

Its program `f32-scratch` is a device with such a memory: `--device-program core=<file>`.

A `Backend` without memory of its own can say yes to `imitates_memories`, as the CPU backend does: then every value is in the memory of the host, whatever its type says.

Not yet possible: communication without the host.
