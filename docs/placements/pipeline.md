# Put layers on different nodes

Two layers on two nodes:

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
$ cat pipeline/pipeline.logical.moonlet
step(x : {tok:8, h:4}, w : {h}):
  return silu(x * w)

net(x : {tok, h}, w : {layer:2, h}):
  return repeat step over layer (x, w)
$ cat pipeline/pipeline.place.moonlet
place net on G:
  node: layer
$ moonlet compile pipeline -o - | sed -n '/^program/,$p'
pipeline: model pipeline, topology four-chips, placement pipeline
program
  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^ @node:0
  chip:ld1@0: load w[layer:2=0, h] ← ext → w@0 : {h:4} f32 ^ @node:0
  chip:ld1@1: load w[layer:2=1, h] ← ext → w@1 : {h:4} f32 ^ @node:1
  chip:e1@0: mul x[tok, h], w@0[h] → mul@0 : {tok:8, h:4} f32 ^ @node:0  after(chip:ld1, chip:ld1@0)
  chip:e2@0: silu mul@0[tok, h] → step@0 : {tok:8, h:4} f32 ^ @node:0  after(chip:e1@0)
  ib:sd1@0: send step@0 group=node from=0 to=1 → step@0.to1 : {tok:8, h:4} f32 ^ @node:1  after(chip:e2@0)
  chip:e1@1: mul step@0.to1[tok, h], w@1[h] → mul@1 : {tok:8, h:4} f32 ^ @node:1  after(ib:sd1@0, chip:ld1@1)
  chip:e2@1: silu mul@1[tok, h] → net : {tok:8, h:4} f32 ^ @node:1  after(chip:e1@1)
  return net
```

```console
$ moonlet show pipeline --html pipeline.html
pipeline: model pipeline, topology four-chips, placement pipeline
pipeline.html: open it in a browser
```

<!-- page: pipeline.html at step 3 -->
![Node 0 reads row 0 of w and computes layer 0. ib sends the result to node 1, which reads row 1 of w, computes layer 1, and has the answer.](../images/pipeline.svg)

- **step 2**: `chip:e2@0` ends layer 0 on node 0. Node 1 has nothing to compute yet.
- **step 3**: `ib:sd1@0` sends the result, from each chip to the one in the same place of node 1.
- **step 4**: `chip:e1@1` begins layer 1. Node 0 has nothing left to do.

`w` is one file, `w.npy`, with the weights of both layers. `load w[layer:2=1, h]` reads only layer 1 of it, so each node holds only its own layers. Weights in a group (`params`) have [a file for each layer](../models/layers.md#files).

`node: layer` gives every node a block of layers. What a layer computes, and the weights that only it reads, are then only on the devices of its node: `@node:0` in the type. The rest follows from who reads what:

- What is computed from the result of a layer is where that layer is. So the last node returns the value.
- What comes before the layers is where it is read. If several nodes read it, all devices load or compute it: a table that the first and the last step use, or a value that every layer needs. If the layers need all of such a value and each chip has a piece, it is gathered once, before the layers.
- If a layer reads something that is only on another node, that node sends it: `send`, over the link of the outermost level in which the two differ. Each device sends its piece to the device with the same place in the other node.
- This also works for layers that were written out one by one.

`--stop-after locate` says for every value where it is and why, and what is sent. The compiler stops

- if a step outside of the layers needs results of two nodes, because the placement does not say which of them computes it;
- if something reads the weights of all layers at once;
- if the axes of two repeats are to be divided.
