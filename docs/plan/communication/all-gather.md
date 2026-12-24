# all_gather: put the pieces together

Every device has a piece. After it, every device has all of them. This plan has two levels: the boards divide `tok`, and the cores of a board divide `ffn`:

```python
placement = Placement(model, cores, {"board": "tok", "core": "ffn"})
```

```console
$ cp crates/frontend/python/examples/{small_mlp,four_cores}.py .
$ python -c '
> from four_cores import compile, placement
> compile(placement).show("all-gather.html")'
```

<!-- page: all-gather.html -->

- **step 4**: first `bus:ar1`, an [`all_reduce`](all-reduce.md) in each board, which gives both cores the whole sum `mlp.s`. But a board computed only its half of the rows, `tok:8/board`.
- **step 5**: `cable:ag1` joins the halves over the cables between the boards. Each core gives its half to the core in the same place of the other board, and has all of `mlp` after it.

The reason is `"board": "tok"`: the result has the axis `tok`, and a result is made whole at the end. [Keep a result divided](../../placements/divided-results.md) if you do not need that. In the middle of a plan, the compiler [gathers what an instruction cannot read in pieces](../../placements/gathering.md).
