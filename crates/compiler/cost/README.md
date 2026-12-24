# moonlet-cost

How long would each instruction of a plan take on your hardware? This reads system IR files and computes **facts** about every instruction, such as its bytes and the links that it crosses. **A model turns the facts into times.** Two models are here, and you can [write your own](#writing-a-model).

- **Every time is an estimate.** [How far off it can be](#compared-with-measured-times) was measured only on one CPU.
- **Only single instructions are timed.** Totals add them up, and do not know what overlaps, so they are not the running time.
- **A plan with a loop over pieces** is refused, also one that gives a value for each token. For such a model, [compile it without `--loops`](../../../docs/placements/loops.md).

| What you want | Where |
|---|---|
| know which of two placements is faster | [Comparing two placements](#comparing-two-placements) |
| write down the speed of your hardware | [The constants](#the-constants) |
| only count bytes and multiplications | `moonlet-cost --facts <file>`, and [Facts](#facts) |
| use a formula of your own | [Writing a model](#writing-a-model) |

## Comparing two placements

```bash
cargo install --locked --path crates/compiler/cost   # in the folder of the repository
cd crates/compiler/cost
moonlet-cost --constants example.constants tests/ir/ffn-node-chip.system.moonlet tests/ir/ffn-chip-node.system.moonlet
```

This prints one table for each file, and then compares them. The two files here have the same expression and topology (`node 2 × chip 2`, nvswitch 900 GB/s, ib 50 GB/s). Only the order of the digits that divide `ffn` differs. The end of the output:

| binary | kind | (1) count | (2) count | (1) basic estimate (s) | (2) basic estimate (s) | (1) ring estimate (s) | (2) ring estimate (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chip | load | 2 | 2 | — | — | — | — |
| chip | matmul | 1 | 1 | 8.000e-11 | 8.000e-11 | — | — |
| ib | all_gather | 1 | 1 | 5.005e-6 | 5.003e-6 | 5.120e-9 | 2.560e-9 |
| nvswitch | all_gather | 1 | 1 | 1.000e-6 | 1.000e-6 | 7.111e-11 | 1.422e-10 |
| total |  | 5 | 5 | 6.005e-6 (+ 2 without a time) | 6.003e-6 (+ 2 without a time) | 5.191e-9 (+ 3 without a time) | 2.702e-9 (+ 3 without a time) |

In (2) the pieces cross the slow `ib` first, while they are small. So by the formula of `ring`, which has no latency, its time on `ib` is half. At this tiny size latency is nearly everything, so the totals of `basic` are almost equal. `—` is an instruction without a time, and the lines under each table say why it has none.

### The constants

The file of `--constants` is for the model `basic`. It has a name and a number in each line, and `#` starts a comment:

```text
muls_per_s          1e14   # multiplications per second of one device
memory_bytes_per_s  2e12   # bytes per second that one device reads and writes in its own memory
latency.nvswitch    1e-6   # seconds, for each kind of link
latency.cable       5e-6
bytes_per_s.softmax 5e11   # optional: a speed for one instruction, instead of the first two
```

- **The first two are needed.** An unknown name is an error.
- **`latency.<link>`** has the name that the link has in the topology, also one of your own such as `cable`. A communication that crosses a link without this line gets no time.
- **`bytes_per_s.<instruction>`** is for any compute instruction, and for `load`, which has no time without it. The bytes are those read and written.
- **Bandwidths are not here.** They are in the topology, `bw=50`, in GB/s in one direction. They need not be whole: 1 Gb/s Ethernet is `eth bw=0.125`.
- **The values in `example.constants` are only illustrative.** They were not measured and do not come from product tables. Replace them with those of your hardware.

Bytes follow from the element type that each value has in the file: a cell of `bf16`, as in the two files above, takes 2 bytes. To see what another type would cost, change it in the file.

## Example models

| | communication | compute |
|---|---|---|
| `Basic` | latency + bytes × `sharing` ÷ bandwidth. Bytes as in `Ring`. Latency once per instruction, the largest among the link kinds crossed | the longer of multiplication time and memory time, or bytes ÷ `bytes_per_s.<instruction>` if the constants have that line. No time for `load` without it |
| `Ring` | no latency. `all_reduce` with `order=any` or two devices 2(k−1)/k·S, `all_gather` (k−1)/k·S, where S is the size of the value (after gathering, for `all_gather`). Half of that on a `ring` of three or more, and 2/k·S and 1/k·S with `full`. `all_reduce` of three or more devices with a list as its order: [see below](#a-promised-order-costs-more). No formula for the others | not covered |
| `examples/tree.rs` | reduces and broadcasts along a binary tree, whatever the order | not covered |
| `examples/model.py` | same form as `Basic`, reads only JSON | not covered |

Why the shape changes the bytes: through a switch or on a `line` the data goes round one ring (on a line, the way back takes the other direction of the same links); a `ring` carries two, one in each direction, with half of the data each; with `full`, each device sends its 1/k share straight to each other one.

### A promised order costs more

`moonlet compile` writes a list such as `order=[0 1 2 3]` on every sum, so the slower way is the default. To keep a list, `moonlet run` lets the first device of the group receive all values, add them, and send the sum to each other device. One direction of its link then carries (k−1)·S bytes. With 4 devices and S = 1024 bytes that is 3072 bytes for a list, and 1536 for `order=any` in a ring. So if the last digits do not matter, write `order=any`.

On a `ring` the busiest link carries ⌊k/2⌋·S, with `full` S. Two devices add in only one way, and a switch that adds (`switch_reduce`) has the same estimate for every order.

- **The bytes are counted, not timed.** A test counts those of 4 devices over TCP: 3072 for a list, as in the formula.
- **The ring is that of a transport that has one.** The collectives that come with `Transport` gather at the first device for `order=any` too, and the same test counts 3072 there. So 1536 is only right for a transport whose own `all_reduce` is a ring. `all_gather` also goes through the first device there, but its estimate is always that of a ring.
- **It can take up to twice as long.** The first device sends the sum after it has received all values, so the two directions of its link are not busy at the same time. The formula counts one direction.
- **In a group over several levels** all links are taken to carry as much as the one at the first device. A link between two nodes carries less.

## Compared with measured times

`Basic` against `moonlet run --times`: single instructions and products of two matrices on one desktop CPU and its loopback network, with constants fitted to that computer. Other programs were running, so the smallest of many times counts. This says nothing about a GPU or a real network.

**Which of two plans is faster?** Of 83 pairs of ways to split a product or a `softmax` that differed by more than 10 %, the estimated totals were right for 65, equal for 7 and wrong for 11. The plan with the lowest estimate took at most 1.5 times as long as the fastest one. Without `bytes_per_s.load` it was 63, 10 and 10, and 3.3 times.

- **Constants have to be measured.** With those of `example.constants` the compute times are up to 3000 times too short.
- **`softmax` and `silu` need a speed of their own.** They have no count of multiplications, and memory time alone was 11 and 4.5 times too short. With `bytes_per_s.softmax` and `bytes_per_s.silu` the estimates were within 2 % for `softmax` and 3 % for `silu` from 16384 cells on.
- **The shape of a `matmul` is not in the facts.** With 262144 multiplications each, 8×64×512 took 36 µs and 512×512×1 took 1396 µs, because that CPU is fast along the last axis of the result.
- **`load` of a piece that is scattered** over the file is not in the facts either. If its parts are more than 4 KiB apart, each of them is read by itself.
- **Element types.** The CPU computes everything in `f64` and rounds, so `f32` was slower there, not twice as fast.
- **Small instructions** take 1 to 2 µs however small they are, which is not in the formula.

## Writing a model

Implement the two functions of `CostModel`. This crate needs no changes. `examples/tree.rs` is a complete example (`cargo run --example tree -- <file> …`).

```rust
use moonlet_cost::*;

struct Mine;
impl CostModel for Mine {
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        Ok(f.muls.ok_or("no multiplication count")? as f64 / 1e14)
    }
    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        Ok(f.slowest(f.bytes_in as f64)?) // the link that finishes last: bytes × sharing ÷ bandwidth
    }
}
// table::instrs(name, &facts(&system)?, &[("mine", &Mine)]), table::compare(…)
```

If a time cannot be determined, return `Err(reason)`. The table shows `—`, and the number of such instructions appears next to the total.

Without Rust, read the JSON of `--facts`. Its fields have the names below, and a missing value is `null`:

```bash
moonlet-cost --facts tests/ir/ffn-node-chip.system.moonlet | python3 examples/model.py
```

## Facts

| compute | |
|---|---|
| `kind` | instruction name |
| `bytes_read`, `bytes_written` | bytes one device reads and writes, padding included. `load` reads from outside, so it reads 0 |
| `muls` | multiplications on one device. Missing for `div`, `sqrt`, `rmsnorm`, `rmsnorm_apply`, `softmax`, `silu`, `exp`, `log`, `cos` and `sin`, which mix in divisions, roots, exponentials and logarithms |

| communication | |
|---|---|
| `kind` | `all_reduce`, `all_gather`, `scatter`, `broadcast`, `send`, `switch_reduce` |
| `bytes_in`, `bytes_out` | bytes one device puts in, and ends up with, padding included |
| `group_size`, `groups` | devices in one group, and groups working at the same time |
| `links` | links crossed: `kind`, `bw` (GB/s in one direction, missing if unknown), `sharing` (number of groups that share this direction of this link), `count` (number of such links, each direction counted) |
| `shape` | if a group is all devices of one level: `switch`, or the `ring`, `line` or `full` of its level line. Missing for a stage, a part of a level and `send` |
| `order` | the `order=` of a sum, as the file writes it: `[0 1 2 3]`, `[[0 1] [2 3]]` or `any`. Missing for instructions that add nothing |

- **The bytes that one link carries** depend on the algorithm (ring, tree), so they are not a fact. An `all_gather` over `level pod = node × 2  eth bw=0.125` in which two groups share a link, and each device gets 128 bytes from the other, takes 128 × 2 ÷ (0.125 × 10⁹) = 2.048e-6 s by the formula of `Ring`. In the JSON, the link is `{"kind": "eth", "bw": 0.125, "sharing": 2, …}`.
- **A path** is a shortest widest path: the one whose slowest link is fastest, among those the shortest, among those the first by element names.
- **Groups** are counted by the digits that are really reduced or gathered, not by the text of `group=`. If a value has only `+chip⟨4⟩` left, `group=chip` works in groups of 4 even when there are 8 chips.
- **Rejected,** with a reason: text with a rule violation, axes without a size, and topologies whose groups differ in size.

## Open questions

The following choices are provisional. They have not been validated and may change.

1. **Links crossed by a group.** With three or more devices, there is no single path for a group. The links are the union of the paths between every two devices in both directions, so that no ring order has to be chosen. For `scatter` and `broadcast` only the paths from the root count, for `send` only those from sender to receiver.
2. **A group that crosses the same link several times** counts as one flow in `sharing`. On such topologies the estimate can be too short.
3. **Links without a bandwidth** cannot be compared. If links with a bandwidth connect the two elements, those are used; otherwise the shortest path over all links. `bw` of such a link is missing.
4. **Parallel links.** If several links join the same two elements, only the first by kind name is used.
5. **`switch_reduce`** paths are counted by the same rules, and no included model has a formula of its own for it.

## Licence

Apache-2.0, see `LICENSE`.
