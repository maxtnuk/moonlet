# Write a device with several memories

This is for a device program of your own. The CPU backend [only imitates memories](../running/memories.md).

A topology can give a device more than one memory ([SPEC 3.10](../../SPEC.md#310-memory-provisional)). `Device::memories` of [your backend](device.md) says the names of those besides the default one, and a program with a value in another is refused before it starts. The names are chosen by whoever writes the topology, so a device should get them when it is made: `Single::with("scratch", 512 << 10)`. Then:

- `open` gets a `Share` for every `memory` line of the topology. `Share::bytes` is the size divided by the number of devices that share it, which is what this device may use, and `share.check_fits(used, more)` is an error if a value has no room. Without `memory` lines there are no shares.
- `allocate` is told the memory in `ty.memory`. If it finds no place, the run stops with its error. The verifier has only added up the values (ME4), so this can happen to a program without violations.
- The executor copies whenever a value goes into another memory.
- Whether an instruction may read a memory is for the device to say. [`f32-memory`](../../examples/f32-memory) computes `matmul`, `mul` and `add` only in its second memory, if it has one, and refuses other programs before they start.

Its program `f32-scratch` is a device with such a memory: `--device-program core=<file>`.

A `Backend` without memory of its own can say yes to `imitates_memories`, as the CPU backend does: then every value is in the memory of the host, whatever its type says.

Not yet possible: communication without the host.
