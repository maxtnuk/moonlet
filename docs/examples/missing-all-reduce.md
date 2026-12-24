# A missing all_reduce

Each of two processes has half of the weights, and adds up only its own half. Nobody adds up the two parts:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

With `reduce=False` nothing fails. The shapes are right, and both ranks have a result, but a wrong one. The program ran inside of a [`Log`](../pytorch/record.md), and `moonlet follow` compares the logs with the plan:

```console
$ cp -r examples/llama-mlp my-layer && cd my-layer
$ cat two-chips.place.moonlet
place mlp on G:
  chip: ffn
$ moonlet compile . --topo two-chips --place two-chips -o plan.system.moonlet
.: model mlp, topology two-chips, placement two-chips
$ moonlet follow plan.system.moonlet logs/no-reduce
different
  rank 0 1, distributed.py:34: the result is mlp.p, before the ranks added up their parts
  rank 0 1: never does nvswitch:ar1: all_reduce of mlp.p
```

Line 34 is the call of `mlp`, whose result this is. `mlp.p` is a part of the sum `mlp`, and `nvswitch:ar1` the line of the plan that no rank did. Why is it there?

```console
$ moonlet show plan.system.moonlet nvswitch:ar1
nvswitch:ar1  all_reduce mlp.p → mlp  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m3 matmul sums over ffn (sum ffn), and ffn is split over chip
             m1 matmul, e1 silu, m2 matmul, e2 mul keep ffn
             ld2 load gate, ld3 load up, ld4 load down read only the device's
               piece of ffn
  needed by  the result mlp must be the complete sum
```

`ffn` is divided, and the last product sums over it. So each chip has only a part of the sum:

```console
$ moonlet show plan.system.moonlet --html missing.html --from . --topo two-chips --place two-chips
.: model mlp, topology two-chips, placement two-chips
missing.html: open it in a browser
```

<!-- page: missing.html at step 5 -->

- **step 5**: `chip:m3` makes `mlp.p`. This is what the program returned.
- **step 6**: `nvswitch:ar1` is the step that no rank did. A click on `mlp` says why it is there.

The logs [as a page](../pytorch.md#what-happens) end after step 5.

The way from your own code to this answer is in [Check a PyTorch layer, step by step](../pytorch.md).
