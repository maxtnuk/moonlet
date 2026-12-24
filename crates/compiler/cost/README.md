# moonlet-cost

How long would each instruction of a plan take on your hardware? This crate and its command compute **facts** about every instruction, such as its bytes and the links that it crosses, and a model turns the facts into times.

| You want to | Read |
|---|---|
| know which of two placements is faster, by an estimate | [Estimate the cost](../../../docs/cost.md) |
| know the formulas | [Formulas for estimates](../../../docs/cost/models.md) |
| know how much of the communication is hidden | [Does computing hide the communication?](../../../docs/cost/overlap.md) |
| know how far off they are | [Errors of an estimate](../../../docs/cost/measured.md) |
| only count bytes and multiplications | [Facts about every instruction](../../../docs/cost/facts.md) |

## Writing a model

Implement the two functions of `CostModel`. This crate needs no changes. `examples/tree.rs` is a complete example (`cargo run --example tree -- <file> …`).

```rust
use moonlet_cost::*;

struct Mine;
impl CostModel for Mine {
    fn compute_time(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        Ok(f.muls.ok_or("no multiplication count")? as f64 / 1e14)
    }
    fn communication_time(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        Ok(f.slowest(f.bytes_in as f64)?) // the link that finishes last: bytes × sharing ÷ bandwidth
    }
}
// table::instrs(name, &facts(&system)?, &[("mine", &Mine)]), table::compare(…)
```

If a time cannot be determined, return `Err(reason)`. The table shows `—`, and the number of such instructions appears next to the total.

Without Rust, read the JSON of `--facts`. Its fields have the names of the [facts](../../../docs/cost/facts.md), and a missing value is `null`:

```bash
moonlet-cost --facts tests/ir/ffn-node-chip.system.moonlet | python3 examples/model.py
```

## Open questions

The following choices are provisional. They have not been validated and may change.

1. **Links crossed by a group.** With three or more devices, there is no single path for a group. The links are the union of the paths between every two devices in both directions, so that no ring order has to be chosen. For `scatter` and `broadcast` only the paths from the root count, for `send` only those from sender to receiver.
2. **A group that crosses the same link several times** counts as one flow in `sharing`. On such topologies the estimate can be too short.
3. **Links without a bandwidth** cannot be compared. If links with a bandwidth connect the two elements, those are used; otherwise the shortest path over all links. `bw` of such a link is missing.
4. **Parallel links.** If several links join the same two elements, only the first by kind name is used.
5. **`switch_reduce`** paths are counted by the same rules, and no included model has a formula of its own for it.

## Licence

Apache-2.0, see `LICENSE`.
