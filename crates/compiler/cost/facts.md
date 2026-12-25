# Facts about every instruction

They are printed as JSON, and need no constants:

```bash
cd crates/compiler/cost
moonlet-cost --facts tests/ir/ffn-node-chip.system.moonlet | python3 examples/model.py
```

```text
tests/ir/ffn-node-chip.system.moonlet
  nvswitch:ag1  estimate 1.000071e-06 s
  ib:ag2  estimate 1.005120e-06 s
  communication total  estimate 2.005191e-06 s (0 without a time)
```

The fields have the names below, and a missing value is `null`. `examples/model.py` is a small model that reads them. In Rust, a model [implements two functions](README.md#writing-a-model).

| compute | |
|---|---|
| `kind` | instruction name |
| `bytes_read`, `bytes_written` | bytes one device reads and writes, padding included. `load` reads from outside, so it reads 0. An instruction that only takes a part, such as `cut`, `select`, `pad` and `trim`, reads as many cells as it writes, or all if it has fewer. `lookup` reads one cell of the table for every cell that it writes, and all ids. With a split table that is the most that a device can read, because it writes 0 for the rows of others. `update` counts with the whole table, although the executor writes only the new rows if nothing else needs the old table |
| `muls` | multiplications on one device. Missing for `div`, `reciprocal`, `sqrt`, `rmsnorm`, `rmsnorm_apply`, `softmax`, `silu`, `exp`, `log`, `erf`, `cos` and `sin`, which mix in divisions, roots, exponentials and logarithms |
| `steps` | cells along the axis of `over=`, if it is not the last axis of the first input: 512 for `softmax x[tok, h] over=tok` with 512 tokens. 0 for all others |
| `bytes_permuted` | those of `bytes_read` that a `matmul` made with an axis of both inputs behind another one, as `head` in `y[tok, head, t]`. PyTorch multiplies with `head` in front, so in memory the cells have another order than `y` says |
| `elsewhere` | only if values are in [several memories](../../../docs/plan/memory.md): of the bytes read and written, those that are not in the default memory, `{"sram": 800}` |
| `across` | also only then, for a `copy`, or a `pad` or `trim` into another memory: `memory` and `from`, as in the `memory` line whose `from` joins the two, its `bw` (missing if unknown), and the `bytes` that go from one to the other, without padding |

| communication | |
|---|---|
| `kind` | `all_reduce`, `all_gather`, `all_to_all`, `scatter`, `broadcast`, `send`, `switch_reduce` |
| `bytes_in`, `bytes_out` | bytes one device puts in, and ends up with, padding included |
| `group_size`, `groups` | devices in one group, and groups working at the same time |
| `links` | links crossed: `kind`, `bw` (GB/s in one direction, missing if unknown), `sharing` (number of groups that share this direction of this link), `count` (number of such links, each direction counted) |
| `shape` | if a group is all devices of one level: `switch`, or the `ring`, `line` or `full` of its level line. Missing for a stage, a part of a level, and `send`. Over the links of `edge` lines: [see below](#links-of-edge-lines) |
| `order` | the `order=` of a sum, as the file writes it: `[0 1 2 3]`, `[[0 1] [2 3]]` or `any`. Missing for instructions that add nothing |

- **The bytes that one link carries** depend on the algorithm (ring, tree), so they are not a fact. An `all_gather` over `level pod = node × 2  eth bw=0.125` in which two groups share a link, and each device gets 128 bytes from the other, takes 128 × 2 ÷ (0.125 × 10⁹) = 2.048e-6 s by the formula of `Ring`. In the JSON, the link is `{"kind": "eth", "bw": 0.125, "sharing": 2, …}`.
- **A path** crosses only links of the kind that the line names: `pcie:ar1` has the time of `pcie`, also if there is `nvlink` between some of the devices. If these links alone do not join two devices, those of the levels are used too (chip → node → `ib` → node → chip), and then those of `edge` lines (chip → network card → `ib` → …). Among such paths it is a shortest widest one: the one whose slowest link is fastest, among those the shortest, among those the first by element names. For a `move`, which names no other link than one on it, it is the shortest widest path over all links.
- **Groups** are the devices that differ in what `group=` names. With `split chip = chip.a:4 × chip.b:2`, `group=chip.a` works in groups of 4, of which a node of 8 chips has 2.
- **A loop over [pieces](../../../docs/placements/in-pieces.md)** gives the facts of its lines once for every round, with the number of the round: `{"at": "chip:m1", "rounds": [3], …}`. For a loop inside of another one, the outer number comes first. With `ahead`, the rounds are in the order in which they overlap. Loops over layers have a name for each layer instead, such as `chip:m1@3`.
- **Rejected,** with a reason: text with a rule violation, axes without a size, and topologies whose groups differ in size.

## Links of `edge` lines

The topology does not say what they make. A line over them, also a stage, has the shape `ring` or `full` if the links that it crosses are exactly that in every group, between three or more of its own devices. It then has the same estimate as a level with this shape. Three chips that are joined each with each are a `ring`, which takes the same time.

Otherwise there is no shape, and the time is that of a `line`. Take four chips in a ring of `nvlink`:

| | shape |
|---|---|
| all links have `bw=900` | `ring` |
| one has `bw=10` | none: every path goes the other way round, over the faster ones |
| two have `bw=300` | `ring`, and the slower ones count |
| one more link with `bw=900`, from chip 0 to 2 | none |
| in one node a ring, and in the other a line | none |
