# moonlet-cost: facts and estimated times per instruction

[한국어](README.ko.md)

Reads a Moonlet system IR file and computes **facts** about every instruction. **A model that you write turns facts into time.** Nothing here has been compared with measured times, so every time is an **estimate**. Only single instructions are timed; overlap between communications and the total running time are not covered.

```bash
# in crates/compiler/cost
cargo build
T=../../../target/debug/moonlet-cost
$T --elem-bytes 2 --constants example.constants tests/ir/ffn-node-chip.system.moonlet tests/ir/ffn-chip-node.system.moonlet   # one table per file, and a comparison
$T --elem-bytes 2 --facts tests/ir/ffn-node-chip.system.moonlet | python3 examples/model.py                                   # facts only, as JSON
```

- `--elem-bytes` is the number of bytes per element. It is required, and the same number is used for all values: the element types in the IR are not used yet.
- The values in `example.constants` are only illustrative. They were not measured and do not come from product tables. Replace them with those of your hardware.

## Writing a model

Implement the two functions of `CostModel`. This crate needs no changes. `examples/tree.rs` is a complete example (`cargo run --example tree -- 2 <file> …`).

```rust
use moonlet_cost::{models::slowest, *};

struct Mine;
impl CostModel for Mine {
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, String> {
        Ok(f.muls.ok_or("no multiplication count")? as f64 / 1e14)
    }
    fn comm(&self, f: &CommFacts) -> Result<Seconds, String> {
        slowest(&f.links, f.bytes_in as f64) // the link that finishes last: bytes × sharing ÷ bandwidth
    }
}
// table::instrs(name, &facts(&system, 2)?, &[("mine", &Mine)]), table::compare(…)
```

If a time cannot be determined, return `Err(reason)`. The table shows `—`, and the number of such instructions appears next to the total.

Without Rust, read the JSON of `--facts`. Field names are those below, and a missing value is `null` (see `examples/model.py`).

## Facts

| compute | |
|---|---|
| `kind` | instruction name |
| `bytes_read`, `bytes_written` | bytes one device reads and writes, padding included. `load` reads from outside, so it reads 0 |
| `muls` | multiplications on one device. Missing for `rmsnorm`, `rmsnorm_apply`, `softmax` and `silu`, which mix in divisions, roots and exponentials |

| communication | |
|---|---|
| `kind` | `all_reduce`, `all_gather`, `scatter`, `broadcast`, `send`, `switch_reduce` |
| `bytes_in`, `bytes_out` | bytes one device puts in, and ends up with, padding included |
| `group_size`, `groups` | devices in one group, and groups working at the same time |
| `links` | links crossed: `kind`, `bw` (GB/s in one direction, missing if unknown), `sharing` (number of groups that share this direction of this link), `count` (number of such links, each direction counted) |
| `shape` | if a group is all devices of one level: `switch`, or the `ring`, `line` or `full` of its level line. Missing for a stage, a part of a level and `send` |

How many bytes one link carries depends on the algorithm (ring, tree), so it is not a fact.

A path is a shortest widest path: the one whose slowest link is fastest, among those the shortest, among those the first by element names.

Groups are counted by the digits that are really reduced or gathered, not by the text of `group=`. If a value has only `+chip⟨4⟩` left, `group=chip` works in groups of 4 even when there are 8 chips.

Text with a rule violation, axes without a size, and topologies whose groups differ in size are rejected with a reason.

## Open questions

The following choices are provisional. They have not been validated and may change.

1. **Links crossed by a group.** With three or more devices, there is no single path for a group. The links are the union of the paths between every two devices in both directions, so that no ring order has to be chosen. For `scatter` and `broadcast` only the paths from the root count, for `send` only those from sender to receiver.
2. **A group that crosses the same link several times** counts as one flow in `sharing`. On such topologies the estimate can be too short.
3. **Links without a bandwidth** cannot be compared. If links with a bandwidth connect the two elements, those are used; otherwise the shortest path over all links. `bw` of such a link is missing.
4. **Parallel links.** If several links join the same two elements, only the first by kind name is used.
5. **`switch_reduce`** paths are counted by the same rules, and no included model has a formula of its own for it.

## Example models

| | communication | compute |
|---|---|---|
| `Basic` | latency + bytes × `sharing` ÷ bandwidth. Bytes as in a ring. Latency once per instruction, the largest among the link kinds crossed | the longer of multiplication time and memory time. No time for `load` |
| `Ring` | no latency. `all_reduce` 2(k−1)/k·S, `all_gather` (k−1)/k·S, where S is the size of the value (after gathering, for `all_gather`). Half of that on a `ring` of three or more, and 2/k·S and 1/k·S with `full`. No formula for the others | not covered |
| `examples/tree.rs` | reduces and broadcasts along a binary tree | not covered |
| `examples/model.py` | same form as `Basic`, reads only JSON | not covered |

Why the shape changes the bytes: through a switch or on a `line` the data goes round one ring (on a line, the way back takes the other direction of the same links); a `ring` carries two, one in each direction, with half of the data each; with `full`, each device sends its 1/k share straight to each other one.

## Comparing two placements (estimates)

Same expression and topology (`node 2 × chip 2`, nvswitch 900, ib 50); only the order of the digits that split ffn differs. This is the end of the output of the first command above.

- (1) tests/ir/ffn-node-chip.system.moonlet
- (2) tests/ir/ffn-chip-node.system.moonlet

| binary | kind | (1) count | (2) count | (1) basic estimate (s) | (2) basic estimate (s) | (1) ring estimate (s) | (2) ring estimate (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chip | load | 2 | 2 | — | — | — | — |
| chip | matmul | 1 | 1 | 8.000e-11 | 8.000e-11 | — | — |
| ib | all_gather | 1 | 1 | 5.005e-6 | 5.003e-6 | 5.120e-9 | 2.560e-9 |
| nvswitch | all_gather | 1 | 1 | 1.000e-6 | 1.000e-6 | 7.111e-11 | 1.422e-10 |
| total |  | 5 | 5 | 6.005e-6 (+ 2 without a time) | 6.003e-6 (+ 2 without a time) | 5.191e-9 (+ 3 without a time) | 2.702e-9 (+ 3 without a time) |

(2) crosses the slow ib first, while the pieces are small, so by the ring formula its ib time is half. At this tiny size latency is nearly everything, so the totals of the basic model are almost equal.

## Licence

Apache-2.0, see `LICENSE`.
