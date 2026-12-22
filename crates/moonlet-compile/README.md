# moonlet-compile

From a model and a **placement**, which says how the model is divided over the devices, to a system IR file.

**It does not write IR yet.** So far it reads placements, checks them against the model and the topology, and says how every value is divided.

It does what the placement says and looks for no better one. Finding a good placement is up to you or to another program; `moonlet-cost` and `moonlet time` help to compare two of them.

## Five minutes

A placement names the two files that it belongs to, and the function to place. This is all of [`examples/mlp.place.moonlet`](examples/mlp.place.moonlet):

```text
use mlp.logical.moonlet
use two-nodes.topo.moonlet

place model on G:
  node: layer  # the first node computes layers 0 to 2
  chip: (hidden:2 · ffn)
```

The model is written for one device ([README](../moonlet-logical/README.md)), and the topology says which devices there are. A line reads: *divide this axis over these devices*.

```console
$ moonlet compile --check examples/mlp.place.moonlet
levels: node 2, chip 8
split chip = chip⟨2⟩ × chip⟨4⟩
divided: hidden:6/chip⟨2⟩
divided: ffn:16/chip⟨4⟩
layers: layer over node, 3·2 each

model
  x : {tok:8, hidden:6/chip⟨2⟩} ^node ^chip⟨4⟩
  layers_up : {layer:5, hidden:6/chip⟨2⟩, ffn:16/chip⟨4⟩} ^node
  layers_down : {layer:5, ffn:16/chip⟨4⟩, hidden:6/chip⟨2⟩} ^node

mlp
  x : {tok:8, hidden:6/chip⟨2⟩} ^node ^chip⟨4⟩
  p_up : {hidden:6/chip⟨2⟩, ffn:16/chip⟨4⟩} ^node
  p_down : {ffn:16/chip⟨4⟩, hidden:6/chip⟨2⟩} ^node
```

### Lines

| Line | Meaning |
|---|---|
| `chip: ffn` | Every chip of a node has a piece of `ffn`, in all values that have this axis. |
| `node,chip: ffn` | One piece for each chip of all nodes. The outer level comes first, and counts most: node 0 has the first half. |
| `chip: (kv · g)` | The chips are divided among two axes. `kv` gets the outer part, and as many pieces as it has entries; `g` gets the devices that are left. |
| `chip: (hidden:2 · ffn)` | The same, with a number of pieces. |
| `chip: layers.up.ffn, head.vocab` | Only these inputs are divided. |
| `node: layer` | `layer` is an axis of `repeat`: each node computes a block of layers. The blocks differ by at most one layer. |
| `node: layer (12·10·10)` | The same, with the sizes of the blocks. |
| `ffn → (chip·node)` | Changes which level counts most when the pieces are numbered. |

What no line names is not divided. `#` starts a comment.

### Sizes that do not divide

`ffn:32` over 3 chips is padded with zeros to 33, so that every piece has the same size: `ffn:32▹33{0}/chip`. If a piece has only padding, there is a warning. Layers are never padded.

### Mistakes

An axis or level that does not exist, an axis divided twice, two axes of one value over the same devices, numbers that do not fit: all of them are errors with their line, and all that can be found are reported at once.

```console
$ moonlet compile --check tests/invalid/many.place.moonlet
tests/invalid/many.place.moonlet:4:9: there is no axis fnn in model
  | chip: fnn
  |       ^
  help: did you mean ffn?
tests/invalid/many.place.moonlet:5:3: the topology has no level chipp to divide something over. It has pod (2), node (3), chip (8)
  | chipp: kv
  | ^
  help: did you mean chip?
tests/invalid/many.place.moonlet:6:9: there are 2 sizes, but 3 times node to give layers to
  | node: layer (1·2)
  |       ^
tests/invalid/many.place.moonlet:6:9: these are 3 layers, but layer has 6
  | node: layer (1·2)
  |       ^
tests/invalid/many.place.moonlet:8:8: hidden is divided twice
  | pod: hidden
  |      ^
  help: to divide it over several levels, write them in one line: node,chip: hidden
```

## In Rust

`Placement::parse` reads and `to_string` writes. `bind` gives a `Plan`, which later steps use alone:

```rust
use moonlet_compile::{bind, Placement};

let model = moonlet_logical::File::parse("f(x : {t:8}):\n  return silu(x)\n").unwrap();
let (flat, _) = moonlet_logical::flatten(&model, Default::default()).unwrap();
let topology = moonlet::Topology::parse("g.topo.moonlet", "level chip device\nlevel node = chip × 4  nvswitch bw=900\n").unwrap();
let placement: Placement = "place f on G:\n  chip: t\n".parse().unwrap();
let (plan, _) = bind(&placement, &flat, &topology).unwrap();
assert_eq!(plan.axes()[0].to_string(), "t:8/chip");
```

Nothing is global, inputs are never changed, and all types can go to other threads.
