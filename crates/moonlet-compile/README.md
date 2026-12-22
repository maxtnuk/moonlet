# moonlet-compile

From a model and a **placement**, which says how the model is divided over the devices, to a system IR file.

It does what the placement says and looks for no better one. Finding a good placement is up to you or to another program; `moonlet-cost` and `moonlet time` help to compare two of them.

**So far it writes IR only for topologies with one level**, without padding and with the layers not divided. For everything else it checks the placement, says what is missing, and stops.

## Five minutes

A placement names the two files that it belongs to, and the function to place. This is all of [`examples/one-node.place.moonlet`](examples/one-node.place.moonlet):

```text
use mlp.logical.moonlet
use one-node.topo.moonlet

place mlp on G:
  chip: ffn
```

The [model](examples/mlp.logical.moonlet) is written for one device ([README](../moonlet-logical/README.md)), and the [topology](examples/one-node.topo.moonlet) says which devices there are. The line reads: *divide this axis over these devices*. The rest follows from it:

```console
$ moonlet compile examples/one-node.place.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:6} ^
  chip:ld2: load p_up ← ext → p_up : {hidden:6, ffn:16/chip}
  chip:ld3: load p_down ← ext → p_down : {ffn:16/chip, hidden:6}
  chip:m1: matmul x[tok, hidden], p_up[hidden, ffn/chip] contract=hidden → up : {tok:8, ffn:16/chip}  after(chip:ld1, chip:ld2)
  chip:e1: silu up[tok, ffn/chip] → silu : {tok:8, ffn:16/chip}  after(chip:m1)
  chip:m2: matmul silu[tok, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p : {tok:8, hidden:6} +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce down.p group=chip op=sum → down : {tok:8, hidden:6} ^  after(chip:m2)
  chip:e2: add x[tok, hidden], down[tok, hidden] → mlp : {tok:8, hidden:6} ^  after(chip:ld1, nvswitch:ar1)
  return mlp
```

`-o <file>` writes it to a new file. To see why there is an `all_reduce`, look at the program one step earlier. For every value it says what a device has of it, and which rule says so:

```console
$ moonlet compile --stop-after divide examples/one-node.place.moonlet
levels: chip 2
divided: ffn:16/chip

mlp
  x : {tok:8, hidden:6} ^
      input: the placement divides none of its axes
  p_up : {hidden:6, ffn:16/chip}
      input: the placement divides ffn over chip
  p_down : {ffn:16/chip, hidden:6}
      input: the placement divides ffn over chip
  up : {tok:8, ffn:16/chip}
      matmul x[tok, hidden], p_up[hidden, ffn/chip] contract=hidden
      ffn stays divided over chip, as in p_up
  silu : {tok:8, ffn:16/chip}
      silu up[tok, ffn/chip]
      ffn stays divided over chip, as in up
  down : {tok:8, hidden:6} ^
      matmul silu[tok, ffn/chip], p_down[ffn/chip, hidden] contract=ffn
      ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
  mlp : {tok:8, hidden:6} ^
      add x[tok, hidden], down[tok, hidden]
      nothing that it reads is divided
  return mlp

rules (keep: stays divided; sum: becomes a partial sum; whole: must not be divided; * without a rule: keep)
  add a{*}, b{*} → {*}
  matmul a{*, contract...}, b{*, contract...} → {*} sum contract
  silu x{*} → {*}
```

### How communication is chosen

Only the inputs are divided by the placement. What a device has of any other value follows from the rules of the instruction that makes it, those in the last lines above. The compiler knows no instruction by what it computes, so [one that you define](../../README.md#adding-an-instruction) works the same way: add its definition to `Context::instructions` ([in Rust](#in-rust); the command knows only the standard ones).

- If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read. This needs no communication.
- A partial sum is added up directly where it is made: `all_reduce`.
- The returned value has to be whole: `all_gather`, at the end.
- If an instruction needs an axis whole that is divided, the compiler stops and says which. The placement does not ask for a gather there.

### Passes

```console
$ moonlet compile --list-passes
flatten: logical file → logical IR
divide: logical IR → divided IR
lower: divided IR → system IR
```

`--print-after <pass>` or `--print-after all` shows the program on the way, on standard error. `--stop-after <pass>` gives it as the result. `--times` says how long each pass takes. `--threads <n>` never changes the result, not a byte.

## Placements

This is [another placement](examples/mlp.place.moonlet) of the same model, for [two levels](examples/two-nodes.topo.moonlet):

```text
use mlp.logical.moonlet
use two-nodes.topo.moonlet

place model on G:
  node: layer  # the first node computes layers 0 to 2
  chip: (hidden:2 · ffn)
```

`--check` only reads it, compares it with the model and the topology, and says how every input is divided. This works for all topologies:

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

A `Context` has everything that does not change: placement, topology, instructions, number of threads. A `Pipeline` has the passes.

```rust
use moonlet_compile::{Context, Ir, Pipeline};

let model = moonlet_logical::File::parse("f(x : {t:8}):\n  return silu(x)\n").unwrap();
let (flat, _) = moonlet_logical::flatten(&model, Default::default()).unwrap();
let topology = moonlet::Topology::parse("g.topo.moonlet", "level chip device\nlevel node = chip × 4  nvswitch bw=900\n").unwrap();
let cx = Context::new("place f on G:\n  chip: t\n".parse().unwrap(), topology);
let done = Pipeline::standard().run(&cx, flat, None).unwrap();
let Ir::System(system) = done.ir else { unreachable!() };
assert!(system.to_string().contains("all_gather"));
```

There are three kinds of IR: `Flat` (the model), `Divided` (what every device has) and `moonlet::System` (the file). A pass goes from one kind to the same or another one. You can add your own, before or after one with a given name; if the kinds do not fit, this is an error. After every pass the result is checked, so a mistake in a pass is found where it happens. [`examples/drop-unread`](../../examples/drop-unread) is a crate with such a pass.

`bind` gives only the `Plan`, how a placement divides the inputs. Nothing is global, inputs are never changed, and all types can go to other threads.
