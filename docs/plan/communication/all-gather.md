# all_gather: put the pieces together

Every device has a piece. After it, every device has all of them. This plan has two levels: the boards divide `tok`, and the cores of a board divide `ffn`:

```console
$ cat examples/small-mlp/rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile examples/small-mlp --topo rack --place rack -o all-gather.system.moonlet
examples/small-mlp: model mlp, topology rack, placement rack
$ moonlet show all-gather.system.moonlet --html all-gather.html --from examples/small-mlp --topo rack --place rack
examples/small-mlp: model mlp, topology rack, placement rack
all-gather.html: open it in a browser
```

<!-- page: all-gather.html -->

- **step 4**: first `bus:ar1`, an [`all_reduce`](all-reduce.md) in each board, which gives both cores the whole sum `mlp.s`. But a board computed only its half of the rows, `tok:8/board`.
- **step 5**: `cable:ag1` joins the halves over the cables between the boards. Each core gives its half to the core in the same place of the other board, and has all of `mlp` after it.

The reason is the line `board: tok`: the result has the axis `tok`, and a result is made whole at the end. [Keep a result divided](../../placements/divided-results.md) if you do not need that. In the middle of a plan, the compiler [gathers what an instruction cannot read in pieces](../../placements/gathering.md).
