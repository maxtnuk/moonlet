# Write a backend

A *backend* computes on one kind of device. It is a crate that implements [`moonlet_runtime::Backend`](../../crates/runtime/runtime/src/compute/backend.rs): its name, whether it can execute an instruction, and the execution. Its `main` is one line, `moonlet_device::interpret(&MyBackend)`.

Every backend must leave 0 in the padded cells of a result, because later instructions rely on it ([SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state)). No run checks this, but `check_rules` does with small values.

Give the program to `moonlet run` with `--device-program <kind>=<file>` ([more](../running/kinds.md)). To add only some instructions to the CPU backend, start from `moonlet_cpu::kernels()` as for [an instruction](instruction.md).

## With memory of its own

A `Backend` gets its inputs from the memory of the host and returns its results there. If the values are to stay in the memory of the device, as on a GPU, implement [`moonlet_runtime::Device`](../../crates/runtime/runtime/src/store/device.rs) instead. Its `open` gives a `Store`, the memory for one run:

| Function | What it does |
|---|---|
| `allocate`, `free` | finds a place for a value, in the memory that is asked for; the value is not needed any more |
| `write`, `read` | copies from the host, and to it |
| `run` | executes one instruction from places to places |
| `copy` | copies within the device, also between its memories. Without it, copies go through the host |
| `clear` | writes 0 into cells of a place. Without it, the zeros come from the host |
| `supports_strided` | whether `run` can use cells that are not neighbours. Without it, the executor copies them first |
| `add_into` | adds one place to another and rounds, for the sums of a [loop](../running/memories.md#loops-over-pieces-and-tokens). Without it, they go through the host |
| `reusable_inputs` | the operands whose place the result can take. Without it, every result gets a new place |

The executor decides what is where. A place is a [`View`](../../crates/runtime/runtime/src/store/device.rs): a buffer, the first cell, and for each axis its size and how far apart neighbours are. The device never sees:

- **padding**: the views have only the actual cells, and the executor writes the 0s with `clear`;
- **instructions that only move cells**: `copy`, `rename`, `unflatten`, `flatten`, `select`, `cut`, `pad`, `trim` give another view of the same cells, or a copy if the result has padding or needs another order. `join` is a copy for each operand;
- **communication**: values that go to another device are read, sent, and written there.

Before a run starts, `Device::supports` is asked about every instruction. If the answer depends on sizes, `Compute::shapes` gives those that `run` will get. Where the cells will be, and how far apart, is known only in `run`.

[`f32-memory`](../../examples/f32-memory) is such a device. Its memory is a `Vec<f32>` for each value, so it runs on every computer. Here is its `add`; along an axis that an operand does not have, `over` uses the same cell again:

```rust
fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
    let y = &y[0];
    let over = |k: usize, axes: &[Along]| -> Result<Vec<f32>, Reason> { Ok(self.cells(&x[k].over(axes)?).collect()) };
    let made: Vec<f32> = match c.op.mnemonic() {
        "add" => over(0, &y.axes)?.iter().zip(over(1, &y.axes)?).map(|(a, b)| a + b).collect(),
        …
    };
    self.put(y, made);
    Ok(())
}
```

For `add`, `reusable_inputs` says `[0, 1]`: a cell of the result can be written where that cell of an operand is. The executor uses the first of these operands that nobody reads later, under any name, and that has the same type and shape and is in the same memory.

Such a device computes in the types of its memory, so its last digits differ from those of the CPU backend. `codec` says which element types it has.

It can also have [several memories](../../crates/runtime/runtime/README.md#write-a-device-with-several-memories).
