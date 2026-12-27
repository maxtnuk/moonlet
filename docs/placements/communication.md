# Rules for the communication

With `{"chip": "ffn"}` in Python or `chip: ffn` in a file, the placement divides the inputs, and [single values](again.md) if a line names them. What a device has of any other value follows from the rules of the instruction that makes it. The command `moonlet compile --stop-after divide` says for each value which rule it was.

- If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read. That needs no communication.
- A partial sum is added up directly where it is made: `all_reduce`.
- Returned values are made whole at the end, with `all_gather`, unless a line [keeps them divided](divided-results.md).
- `rmsnorm` over a divided axis is done in parts: each device sums the squares of its piece (`sumsq`), the sums are added up (`all_reduce`), and with the result each device computes its own piece (`rmsnorm_apply`, with the same `eps`).
- If an instruction cannot read the pieces that the devices have, they are [gathered](gathering.md) directly before it.

For the result of [Getting started](../getting-started.md), it says why there is an `all_reduce`:

<!-- run: { moonlet compile --stop-after divide examples/small-mlp --topo two-chips --place split-ffn | grep -A 2 '^  mlp :'; } 2>&1 | tail -n +2 -->
```console
  mlp : {tok:8, hidden:4} f32 ^
      matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn
      ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
```

## In which order

In which order something is added up or gathered, and in which stages, comes from the topology.

- **Sums go from the inside out**: over the chips of a node first, on the fast links, then over the nodes. With `node,chip: ffn`, the sum over `ffn:16/(node·chip)` is added up in two steps, `+node +chip`.
- **Stages.** If [edges](../advanced/topologies.md) join some devices of a level with faster links, these make their sums first, and the slower links add up the results. With `nvlink` between the chips 0 and 1 and between 2 and 3, a sum over 4 chips is `group=chip[{0 1}{2 3}]` on `nvlink`, and then `group=chip[{0 2}{1 3}]`. If the faster links join all of them, as in a cycle 0 — 1 — 2 — 3 — 0, the sum is one step over these, `group=chip[{0 1 2 3}]` on `nvlink`. This needs a `bw` on the links. A sum over a part of a level has no stages.
- **An `all_gather`, an `all_to_all` or a `send`** is one step, so faster links have to join all of its devices, or the two ends. In that cycle, `nvlink` gathers over all 4 chips and sends from 0 to 1, but `pcie` from 0 to 2. They also have to take less time by [the formulas of the estimates](../../crates/compiler/cost/formulas.md), without latency.
- **An axis over several levels** is gathered with the digit that counts least first, so that each step joins neighbouring pieces. If there is a choice between axes, the inner level comes first.
- If the faster links join parts of different sizes, or not in the same way in every node, a sum is one step over the link of the level, and a warning says why.

## A norm over a divided axis

`rmsnorm` over a divided axis, in its parts. `chips` are the two of Getting started:

```python
def f[tok, h](x: {tok, h}) -> {tok, h}:
    return rmsnorm(x, over=h)


if __name__ == "__main__":
    model = build(f, {"tok": 8, "h": 4})
    placement = Placement(model, chips, {"chip": "h"})
    placement.compile().show("norm.html")
```

<!-- run:
cp crates/frontend/python/examples/{small_mlp,norm}.py .
python norm.py
-->

<!-- page: norm.html at step 1 -->

- **step 1**: `chip:e1`, a `sumsq`, makes one number for each token, from the piece that the chip has.
- **step 2**: `nvswitch:ar1` adds them up. That is all that has to be sent for the norm.
- **step 3**: `chip:e2`, the `rmsnorm_apply`, computes the piece of each chip.
- **step 4**: `nvswitch:ag1` is only there because `f` is returned.

The compiler knows no instruction by what it computes, so [one that you define](../extending/instruction.md) works the same way. Write its `op` line [into the model](../models/own-operations.md), or add it to `Context::instructions` [in Rust](../../crates/compiler/compile/README.md). It can have parts like those of `rmsnorm`, with the `parts` of `ForTools`.

Try it: `python crates/frontend/python/examples/norm.py`, [the whole file](../../crates/frontend/python/examples/norm.py)
