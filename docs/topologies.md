# Describe the devices

A topology says which devices there are, and what joins them. It is a file of its own, `.topo.moonlet`:

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
```

The things that compute are called `chip`. A `node` is two chips, joined by `nvswitch` links of 900 GB/s in each direction.

## The names are yours

Moonlet knows no kind of device or link: `chip`, `node` and `nvswitch` are only names that this file gives. Another machine has others, and [as many levels as you want](placements/levels.md). These are four cores on two boards, and the link between the boards is slow:

```console
$ cat rack.topo.moonlet
level core device
level board = core × 2  bus bw=100
level rack = board × 2  cable bw=10
```

A level like these goes through a switch, so each member can reach each other one directly. With `ring`, `line` or `full` at the end of the line, the members are joined [without a switch](../SPEC.md#12-the-system-file), as in [`grid.topo.moonlet`](../examples/small-mlp/grid.topo.moonlet).

## Lines

| Line | Meaning |
|---|---|
| `level chip device` | what computes. This line is the first one |
| `level node = chip × 8  nvswitch bw=900` | a group of 8, and the links that join them: 900 GB/s in each direction. `bw=` can be left out if it is not known |
| `level row = core × 4  wire bw=100  ring` | the members are joined without a switch, as a `ring`, a `line`, or `full`, each with each |
| `level node[1] = chip × 2  nvswitch` | only the group with this number is different |
| `edge …`, `element …`, `insert …` | links and switches beyond that. Faster links between some of the devices give [sums in stages](placements/levels.md) |
| `memory scratch of core  scratchpad size=512KiB  from dram bw=32` | a [memory](plan/memory.md) of each core, and from where it is filled |
| `compute matmul, mul in scratch` | these instructions need their values in that memory |

The levels go from the inside out. In this file, `#` starts a comment, and `x` can be typed for `×`. [SPEC 1.2](../SPEC.md#12-the-system-file) has the whole grammar.

`moonlet check rack.topo.moonlet` says whether the lines fit together, and `moonlet show rack.topo.moonlet` prints the levels and links that they make.
