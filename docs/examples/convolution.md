# A convolution

A convolution of 3 × 3, with 4 channels in and 4 out. `window` copies the neighbours of each cell, and the product sums over them:

```console
$ cp -r examples/short/convolution my-convolution && cd my-convolution
$ cat convolution.logical.moonlet
conv(x : {n:2, in:4, row:8, col:8}, w : {out:4, in, a:3, b:3}):
  rows = window(x, row -> row, a:3, before=1, after=1)
  both = window(rows, col -> col, b:3, before=1, after=1)
  return both *[in, a, b] w
```

It can be divided by the channels that come out. Each chip has half of the filters, all of `x`, and computes half of the result:

```console
$ cat out.place.moonlet
place conv on G:
  chip: out
$ moonlet compile . --topo two-chips --place out -o out.system.moonlet
.: model convolution, topology two-chips, placement out
$ moonlet show out.system.moonlet | grep all_ -A 2
ag1      all_gather conv
         n:2 row:8 col:8 out:4, gives 1024, holds 2048
         among 0 1
```

Or by the channels that go in. Then each chip has only half of `x`, and a part of the sum:

```console
$ cat in.place.moonlet
place conv on G:
  chip: in
$ moonlet compile . --topo two-chips --place in -o in.system.moonlet
.: model convolution, topology two-chips, placement in
$ moonlet show in.system.moonlet | grep all_
ar1      all_reduce conv  n:2 row:8 col:8 out:4, 2048  among 0 1
```

| Divided | A chip loads | A chip sends |
|---|---|---|
| `out` | 2336 bytes | 1024 bytes |
| `in` | 1312 bytes | 2048 bytes |

Both on one page:

```console
$ moonlet show out.system.moonlet in.system.moonlet --html convolution.html
convolution.html: open it in a browser
```

<!-- page: convolution.html at step 41 -->

- **step 41**: `chip:m1`, the product. In the first plan, a chip reads all windows and half of the filters, and makes half of the channels, `conv.s`. In the second one, it reads half of both, and makes a part of the sum, `conv.p`.
- **step 42**: `nvswitch:ag1` joins two halves in the first plan, and `nvswitch:ar1` adds two parts in the second one.

All steps before copy the neighbours of each cell. The results are the same:

```console
$ moonlet same out.system.moonlet in.system.moonlet --random 3 | head -1
seed 3: looks equal
```

To divide the image itself, by `row`, a chip needs only the edge rows of its neighbour. Moonlet cannot do that yet: every chip would get all windows. The page about [windows](../models/windows.md) has strides, padding and pooling.
