# Links and memories of a topology

[Describe the devices](../topologies.md) has levels of equal groups, each joined by a switch. [The text of a topology](../files/topology.md) can say more, and Python cannot write these lines yet: `Topology.of(Path("my.topo.moonlet"))` reads them from a file.

| Line | Meaning |
|---|---|
| `level row = core × 4  wire bw=100  ring` | the members are joined without a switch, as a `ring`, a `line`, or `full`, each with each. Through a switch, which is meant without such a word, each member reaches each other one directly |
| `level node[1] = chip × 2  nvswitch` | only the group with this number is different |
| `edge …`, `element …`, `insert …` | links and switches beyond that. Faster links between some of the devices give [sums in stages](../placements/communication.md#in-which-order) |
| `memory scratch of core  scratchpad size=512KiB  from dram bw=32` | a [memory](../plan/memory.md) of each core, and from where it is filled |
| `compute matmul, mul in scratch` | these instructions need their values in that memory |

Eight cores in two rows, without a switch:

```console
$ cat examples/small-mlp/grid.topo.moonlet
level core device
level row = core × 4  wire bw=100  ring
level grid = row × 2  wire bw=100  line
```

`moonlet check` says whether the lines fit together, and `moonlet show` prints the levels and links that they make. [SPEC 1.2](../../SPEC.md#12-the-system-file) has the whole grammar.
