# Rules for the communication

The placement divides the inputs, and [single values](again.md) if a line names them. What a device has of any other value follows from the rules of the instruction that makes it. `--stop-after divide` prints these rules in its last lines.

- If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read. This needs no communication.
- A partial sum is added up directly where it is made: `all_reduce`.
- Returned values are made whole at the end, with `all_gather`, unless a line [keeps them divided](divided-results.md).
- `rmsnorm` over a divided axis is done in parts: each device sums the squares of its piece (`sumsq`), the sums are added up (`all_reduce`), and with the result each device computes its own piece (`rmsnorm_apply`, with the same `eps`).
- If an instruction cannot read the pieces that the devices have, they are [gathered](gathering.md) directly before it.

`rmsnorm` over a divided axis, in its parts:

```console
$ mkdir norm && cp examples/small-mlp/two-chips.topo.moonlet norm
$ printf 'f(x : {tok:8, h:4}):\n  return rmsnorm(x, over=h)\n' > norm/norm.logical.moonlet
$ printf 'place f on G:\n  chip: h\n' > norm/norm.place.moonlet
$ moonlet show norm --html norm.html
norm: model norm, topology two-chips, placement norm
norm.html: open it in a browser
```

<!-- page: norm.html at step 1 -->

- **step 1**: `chip:e1`, a `sumsq`, makes one number for each token, from the piece that the chip has.
- **step 2**: `nvswitch:ar1` adds them up. That is all that has to be sent for the norm.
- **step 3**: `chip:e2`, the `rmsnorm_apply`, computes the piece of each chip.
- **step 4**: `nvswitch:ag1` is only there because `f` is returned.

The compiler knows no instruction by what it computes, so [one that you define](../extending/instruction.md) works the same way. Write its `op` line [into the model](../models/own-operations.md), or add it to `Context::instructions` [in Rust](../../crates/compiler/compile/README.md#in-rust). It can have parts like those of `rmsnorm`, with the `parts` of `ForTools`.
