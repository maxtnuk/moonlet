# How communication is chosen

The placement divides the inputs, and [single values](again.md) if a line names them. What a device has of any other value follows from the rules of the instruction that makes it. `--stop-after divide` prints these rules in its last lines.

- If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read. This needs no communication.
- A partial sum is added up directly where it is made: `all_reduce`.
- Returned values are made whole at the end, with `all_gather`, unless a line [keeps them divided](divided-results.md).
- `rmsnorm` over a divided axis is done in parts: each device sums the squares of its piece (`sumsq`), the sums are added up (`all_reduce`), and with the result each device computes its own piece (`rmsnorm_apply`, with the same `eps`).
- If an instruction cannot read the pieces that the devices have, they are [gathered](gathering.md) directly before it.

The compiler knows no instruction by what it computes, so [one that you define](../extending.md#an-instruction) works the same way. Write its `op` line [into the model](../../crates/frontend/logical/README.md#operations-of-your-own), or add it to `Context::instructions` [in Rust](../../crates/compiler/compile/README.md#in-rust). It can have parts like those of `rmsnorm`, with the `parts` of `ForTools`.
