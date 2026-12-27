# Links and memories of a topology

[Describe the devices](../topologies.md) has groups of equal members, each joined by a switch. Most machines need nothing else. Here are links between single devices, and what only a text can say:

| The machine | What it needs |
|---|---|
| all members of a group are joined in the same way | `.group` |
| some chips have links of their own | `.group` and `.edges` |
| only some chips are on the same switch | `.group`, `.add` for the switch, and `.edges`: [next page](switches.md) |

## Faster links between some devices

Four chips share `pcie`. Two pairs of them have a faster `nvlink` too. `.edges` takes a list of pairs, and joins the two chips of each:

```python
four = Topology("chip").group("node", 4, "pcie", bw=64)
pairs = four.edges([(0, 1), (2, 3)], "nvlink", bw=900)
```

If `ffn` of the model of [Getting started](../getting-started.md) is divided over the four chips, this is what communicates, and for how long:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/pairs.py .
python pairs.py > said
grep -E '^(four|pairs):' said
-->
```console
four: pcie:ar1 6.00 ns
pairs: nvlink:ar1 0.14 ns
pairs: pcie:ar2 2.00 ns
```

<!-- page: pairs.html at step 4 -->

- **step 4**: an `all_reduce` in each pair adds its two parts. It is `nvlink:ar1`.
- **step 5**: `pcie:ar2` adds the results of the pairs, so less has to cross the slow link.

Without the edges, all four parts are added in one `all_reduce` over `pcie`. The times are [estimates](../cost/estimate.md) from the bandwidths alone. **Give every link a `bw`**: the compiler uses it to see which links are faster.

Only a sum can use links that join some of its chips. An `all_gather` over four chips is in `nvlink` if this joins all four, as in this ring, and in `pcie` otherwise:

```python
ring = four.edges([(c, (c + 1) % 4) for c in range(4)], "nvlink", bw=900)
```

With `tok` divided, the result is gathered:

<!-- run: grep 'by token:' said -->
```console
pairs, by token: pcie:ag1 1.50 ns
ring, by token: nvlink:ag1 0.05 ns
```

For a `send`, only two chips count. If each chip of `pairs` has [its own layers](../placements/pipeline.md), chip 0 sends to chip 1 over `nvlink`, and chip 1 to chip 2 over `pcie`.

**Not every faster link is used.** The devices that communicate must be joined by links of one kind. Between two nodes, a sum uses faster links only if each chip is joined with the chip of the same number. Otherwise, as when only some chips have one, when they are crossed, or when the kind changes on the way, it uses the slow ones, and `compile` warns.

`replace="node"` in `.edges` takes away the links of that level. If those in their place have another name, a plan that has to communicate over the level is refused.

## How a device is named

With one group, a chip is its number: `0` is the first. With more groups it is a tuple with a number for each, the outermost first. The last group is there only once and has none:

```python
racks = (
    Topology("chip")
    .group("node", 4, "pcie", bw=64)  # four chips make a node
    .group("rack", 2, "ib", bw=50)  # two nodes make a rack
    .edges([((..., 0), (..., 1)), ((..., 2), (..., 3))], "nvlink", bw=900)  # two pairs in each node
)
```

- **`(1, 0)`** is chip 0 of node 1.
- **`...`** in front stands for every node. In both devices of a pair it is the same node, so these are two links in each of them.
- **Between nodes,** `[((0, c), (1, c)) for c in range(4)]` joins each chip of node 0 with that of node 1.
- **The order in a pair** says nothing. A link that is there twice is an error.
- **All groups come first.** One more group would give every chip another number.

With `ffn` divided over the four chips of a node, the steps and their times are those of `pairs`, in both nodes at once:

<!-- run: grep '^racks:' said -->
```console
racks: nvlink:ar1 0.14 ns
racks: pcie:ar2 2.00 ns
```

A device that does not exist is an error at its call.

## Lines that only a text has

`Topology.of(Path("my.topo.moonlet"))` reads [the text of a topology](../files/topology.md) from a file. `.edges` and [`.add`](switches.md) can follow it too.

| Line | Meaning |
|---|---|
| `level node[1] = chip × 2  nvswitch` | only the group with this number is different |
| `insert …` | a level between two others |
| `memory scratch of core  scratchpad size=512KiB  from dram bw=32` | a [memory](../plan/memory.md) of each core, and from where it is filled |
| `compute matmul, mul in scratch` | these instructions need their values in that memory |

Eight cores in two rows, without a switch, as a text. In Python, the last words are `shape="ring"` and `shape="line"`:

<!-- run: cat examples/small-mlp/grid.topo.moonlet -->
```console
level core device
level row = core × 4  wire bw=100  ring
level grid = row × 2  wire bw=100  line
```

A `ring`, a `line` and `full`, each with each, join the members directly. Through a switch, which is meant without such a word, each member reaches each other one directly.

`moonlet check` says whether the lines fit together, and `moonlet show` prints the levels and links that they make. [SPEC 1.2](../../SPEC.md#12-the-system-file) has the whole grammar.

Try it: `python crates/frontend/python/examples/pairs.py`, [the whole file](../../crates/frontend/python/examples/pairs.py)
