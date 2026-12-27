# Links and memories of a topology

[Describe the devices](../topologies.md) has groups of equal members, each joined by a switch. Here are links between single devices, and what only a text can say.

## Faster links between some devices

Four chips share `pcie`. Two pairs of them have a faster `nvlink` too. An `.edge` joins two devices:

```python
four = Topology("chip").group("node", 4, "pcie", bw=64)
pairs = four.edge("chip[0]", "chip[1]", "nvlink", bw=900).edge("chip[2]", "chip[3]", "nvlink", bw=900)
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
ring = four
for c in range(4):
    ring = ring.edge(f"chip[{c}]", f"chip[{(c + 1) % 4}]", "nvlink", bw=900)
```

With `tok` divided, the result is gathered:

<!-- run: grep 'by token:' said -->
```console
pairs, by token: pcie:ag1 1.50 ns
ring, by token: nvlink:ag1 0.05 ns
```

For a `send`, only two chips count. If each chip of `pairs` has [its own layers](../placements/pipeline.md), chip 0 sends to chip 1 over `nvlink`, and chip 1 to chip 2 over `pcie`.

## How a device is named

`chip[0]` is the first chip. With more groups, a device has more numbers, the outermost first. The last group is there only once and has none:

```python
racks = (
    Topology("chip")
    .group("node", 4, "pcie", bw=64)  # four chips make a node
    .group("rack", 2, "ib", bw=50)  # two nodes make a rack
    .edge("chip[n, 0]", "chip[n, 1]", "nvlink", bw=900)  # two chips of each node
    .edge("chip[n, 2]", "chip[n, 3]", "nvlink", bw=900)  # and the other two
)
```

- **`chip[1, 0]`** is chip 0 of node 1.
- **`n`** stands for every node, so this is one link in each of them.
- **All groups come first.** One more group would give every chip another number.

With `ffn` divided over the four chips of a node, the steps and their times are those of `pairs`, in both nodes at once:

<!-- run: grep -v -E '^(four|pairs)|by token:' said -->
```console
racks: nvlink:ar1 0.14 ns
racks: pcie:ar2 2.00 ns
```

`print(racks)` shows the text, and a name that does not exist is an error at its call.

## Elements

`.element("nic[n, 0..1]", "nic")` adds two network cards to each node, and `.edge("chip[n, c]", "nic[n, c/2]", "pcie")` joins them with the chips: `c` is the number of a chip in its node, and `c/2` is rounded down.

The compiler computes nothing on them, but it uses links that go through one: chips that share an `nvlink` switch add their parts first, and send to each other over it, as with an edge between them. `replace="node"` in an edge takes away the links of that level. If those in their place have another name, a plan that has to communicate over the level is refused.

## Lines that only a text has

`Topology.of(Path("my.topo.moonlet"))` reads [the text of a topology](../files/topology.md) from a file. `.edge` can follow it too.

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
