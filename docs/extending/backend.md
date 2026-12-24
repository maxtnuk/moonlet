# Write a backend

A *backend* computes on one kind of device. It is a crate that implements [`moonlet_runtime::Backend`](../../crates/runtime/runtime/src/compute/backend.rs): its name, whether it can execute an instruction, and the execution. Its `main` is one line, `moonlet_device::interpret(&MyBackend)`.

Every backend must leave 0 in the padded cells of a result, because later instructions rely on it ([SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state)). No run checks this, but `check_rules` does with small values.

Give the program to `moonlet run` with `--device-program <kind>=<file>` ([more](../running/kinds.md)). If the values are to stay in the memory of the device, as on a GPU, [write a backend with memory of its own](device.md). To add only some instructions to the CPU backend, start from `moonlet_cpu::kernels()` as for [an instruction](instruction.md).
