# Check a placement

The files are in [`crates/compiler/compile/examples`](../../crates/compiler/compile/examples):

```console
$ cp -r crates/compiler/compile/examples placements && cd placements
```

`moonlet show` only reads a placement, compares it with the model and the topology, and says how every input is divided. This one is for [two levels](../../crates/compiler/compile/examples/mlp/two-nodes.topo.moonlet):

```console
$ cat mlp/two-nodes.place.moonlet
place model on G:
  node: layer  # the first node computes layers 0 to 2
  chip: (hidden:2 · ffn)
```

```console
$ moonlet show mlp --topo two-nodes --place two-nodes
mlp: model mlp, topology two-nodes, placement two-nodes
levels: node 2, chip 8
split chip = chip⟨2⟩ × chip⟨4⟩
divided: hidden:6/chip⟨2⟩
divided: ffn:16/chip⟨4⟩
layers: layer over node, 3·2 each

model
  x : {tok:8, hidden:6/chip⟨2⟩} f32 ^node ^chip⟨4⟩
  layers_up : {layer:5, hidden:6/chip⟨2⟩, ffn:16/chip⟨4⟩} f32 ^node
  layers_down : {layer:5, ffn:16/chip⟨4⟩, hidden:6/chip⟨2⟩} f32 ^node

mlp
  x : {tok:8, hidden:6/chip⟨2⟩} f32 ^node ^chip⟨4⟩
  p_up : {hidden:6/chip⟨2⟩, ffn:16/chip⟨4⟩} f32 ^node
  p_down : {ffn:16/chip⟨4⟩, hidden:6/chip⟨2⟩} f32 ^node
```

## Mistakes

All mistakes that can be found are reported at once, with their lines:

```console
$ moonlet show mlp --topo two-nodes --place mistakes
mlp: model mlp, topology two-nodes, placement mistakes
mlp/mistakes.place.moonlet:2:9: there is no axis fnn in model
  | chip: fnn
  |       ^
  help: did you mean ffn?
mlp/mistakes.place.moonlet:3:3: the topology has no level chipp to divide something over. It has node (2), chip (8)
  | chipp: hidden
  | ^
  help: did you mean chip?
mlp/mistakes.place.moonlet:4:9: there are 3 sizes, but 2 times node to give layers to
  | node: layer (1·2·2)
  |       ^
mlp/mistakes.place.moonlet:6:9: tok is divided twice
  | chip: tok
  |       ^
  help: to divide it over several levels, write them in one line: node,chip: tok
```

If a computation of the model is the reason, the error is in the logical file, with the calls that lead there. The lines of the placement that divide what it reads come after that:

```console
$ moonlet compile heads -o -
heads: model heads, topology one-node, placement heads
heads/heads.logical.moonlet:4:10: heads: the placement does not fit flatten: hd is split, but head counts more and is not split into single cells, so a device would have several separate runs of cells, in 'joined = flatten x {head, hd → hidden}'
  | return flatten(x, head, hd -> hidden)
  |        ^
  help: divide head instead of hd
  in joined, called in line 7: return silu(joined(x))
  divided in heads/heads.place.moonlet:2: chip: hd
```
