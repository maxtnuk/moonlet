# Find out why a line communicates

With the name of a line, the command `moonlet show` answers three questions about one line of communication: what the value is like before it, what made it so, and who needs it to be different. [`rack.place.moonlet`](../../examples/small-mlp/rack.place.moonlet) splits a small model in two ways, over boards and over the cores of a board. `moonlet show rack.system.moonlet bus:ar1` says about the line `bus:ar1` of this plan:

<!-- run:
moonlet compile examples/small-mlp --topo rack --place rack -o rack.system.moonlet 2>&1 | diff - <(printf '%s\n' 'examples/small-mlp: model mlp, topology rack, placement rack')
moonlet show rack.system.moonlet bus:ar1
-->
```console
bus:ar1  all_reduce mlp.p → mlp.s  among core, over bus
  state      +core: each core has only a part of the sum
  made by    m2 matmul sums over ffn (sum ffn), and ffn is split over core
             m1 matmul, e1 silu keep ffn
             ld2 load up, ld3 load down read only the device's piece of ffn
  needed by  the result mlp must be the complete sum
             on the way, ag1 all_gather passes it on
```

For `cable:ag1`, with `--from examples/small-mlp --topo rack --place rack`, which are the files that the plan was made from:

<!-- run: moonlet show rack.system.moonlet cable:ag1 --from examples/small-mlp --topo rack --place rack 2>&1 | tail -n +2 -->
```console
cable:ag1  all_gather mlp.s → mlp  among board, over cable
  state      tok:8/board: each board has 1 of 2 pieces of tok
  made by    m1 matmul, e1 silu, m2 matmul keep tok
             ar1 all_reduce passes it on
             ld1 load x reads only the device's piece of tok
  needed by  the result mlp is returned whole
  begins at  examples/small-mlp/rack.place.moonlet:2: board: tok
```

<!-- run: moonlet show rack.system.moonlet --html why.html --from examples/small-mlp --topo rack --place rack 2>&1 | diff - <(printf '%s\n' 'examples/small-mlp: model mlp, topology rack, placement rack' 'why.html: open it in a browser') -->

<!-- page: why.html at step 5 -->

On [the page of the plan](page.md), a click on a value has the same answers: on the `mlp` that `bus:ar1` makes at **step 4**, or on the one that `cable:ag1` makes at **step 5**.

The first line is there because each core has only a part of a sum, and the second one because each board has only a piece. The plan does not name the placement. With `--from`, the answer ends with the line of the placement that asked for the split.

- *Sums*, *keeps* and *needs all of* are the rules `sum`, `keep` and `whole` that the definition of an instruction gives its axes ([SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state)).
- An axis is followed under its other names too, through `rename`, `flatten` and `unflatten`: `e3 rename keeps tok as t`.
- *On the way* are the lines that would do the same with the value as it was before.

It states what is in the file and gives no advice. If every line that reads a value needs only a piece of it, it says that. [`moonlet show`](../commands/show.md#why-a-line-is-there) lists what it cannot answer.
