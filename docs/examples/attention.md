# Attention, divided by heads

Two heads on two chips. The model is ordinary attention, in which each token sees itself and those before it:

```console
$ cp -r examples/short/attention my-attention && cd my-attention
$ cat attention.logical.moonlet
dim tok:6, hidden:8, head:2, hd:4

params Attn:
  q, k, v : {hidden, head, hd}
  o       : {head, hd, hidden}

attention(x : {tok, hidden}, p : Attn):
  q = x *[hidden] p.q
  k = rename(x *[hidden] p.k, tok -> t where t <= tok)
  v = rename(x *[hidden] p.v, tok -> t where t <= tok)
  seen = softmax((q *[hd] k) / sqrt(size(hd)), over=t)
  return seen *[t] v *[head, hd] p.o
$ cat two-chips.topo.moonlet two-chips.place.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
place attention on G:
  chip: head
```

One line, `chip: head`, divides all four weights:

```console
$ moonlet compile . --topo two-chips --place two-chips -o attention.system.moonlet
.: model attention, topology two-chips, placement two-chips
$ moonlet show attention.system.moonlet
attention.system.moonlet: 2 devices, all do the same

         devices 0 1
load     5 values, 704
compute  13: matmul ×6, rename ×2, scale, position ×2, causal_inf, softmax
ar1      all_reduce attention  tok:6 hidden:8, 192  among 0 1
return   attention

in all   nvswitch ×1, gives 192, makes 192
held     800, at m1
```

![Each chip reads all of x and computes the scores of one head. The last product gives each chip a part of the sum over the heads, and one all_reduce adds the two.](../images/heads.svg)

```console
$ moonlet show attention.system.moonlet --html attention.html
attention.html: open it in a browser
```

<!-- page: attention.html -->

- **step 6**: `chip:m4` makes the scores, `seen_dot`. Each chip has the square of `tok` and `t` for one head, `head:2/chip`.
- **step 10**: `chip:e6` hides the later tokens, with `causal_inf`.
- **step 14**: `nvswitch:ar1` adds the parts of the two heads.

A head needs nothing from another head until the last product, `*[head, hd] p.o`, which sums over the heads. So there is one `all_reduce`, of the size of the result: 6 × 8 cells of 4 bytes are the 192 bytes that each chip gives. With more than two chips, how much a chip really sends [depends on the algorithm](../placements/compare.md).

```console
$ moonlet show attention.system.moonlet nvswitch:ar1
nvswitch:ar1  all_reduce attention.p → attention  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m6 matmul sums over head (sum head), and head is split over chip
             m1 matmul, m2 matmul, e1 rename, m3 matmul, e2 rename, and 5 more
               keep head
             ld2 load p_q, ld3 load p_k, ld4 load p_v, ld5 load p_o read only
               the device's piece of head
  needed by  the result attention must be the complete sum
```

Is it the same as on one chip? Both plans are run with the same random numbers:

```console
$ moonlet compile . --topo one-chip --place one-chip -o one-chip.system.moonlet
.: model attention, topology one-chip, placement one-chip
$ moonlet same one-chip.system.moonlet attention.system.moonlet --random 3 | head -1
seed 3: looks equal
```

- [Write an attention layer](../models/attention.md) explains the model line by line.
- For four heads on four chips, write `head:4` in the model and `chip × 4` in the topology.
- If the weights have the heads and their cells in one axis, as in `nn.Linear`, the placement needs [three lines](../pytorch/attention.md).
