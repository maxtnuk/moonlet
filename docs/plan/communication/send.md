# send: copy a value to another node

One node has a value, and another one needs it. This plan has a layer on each of two nodes:

```console
$ cat crates/compiler/compile/examples/pipeline/pipeline.place.moonlet
place net on G:
  node: layer
$ moonlet compile crates/compiler/compile/examples/pipeline -o send.system.moonlet
crates/compiler/compile/examples/pipeline: model pipeline, topology four-chips, placement pipeline
$ moonlet show send.system.moonlet --html send.html --from crates/compiler/compile/examples/pipeline
crates/compiler/compile/examples/pipeline: model pipeline, topology four-chips, placement pipeline
send.html: open it in a browser
```

<!-- page: send.html -->

- **step 2**, before: `chip:e2@0` makes the result of layer 0, `step@0`, on the chips of node 0. Those of node 1 have nothing to do yet.
- **step 3**: `ib:sd1@0` copies it to node 1. Each chip sends to the chip in the same place of the other node, so two copies are on their way at once.
- **step 4**: `chip:e1@1` begins layer 1 with the copy, `step@0.to1`. Node 0 has nothing left to do.

The reason is the line `node: layer`: layer 1 reads what layer 0 has made, and that is only on node 0. More about such placements: [Put layers on different nodes](../../placements/pipeline.md).
