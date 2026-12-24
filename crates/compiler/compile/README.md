# moonlet-compile

From a model and a **placement**, which says how the model is divided over the devices, to a system IR file.

It does what the placement says and looks for no better one. To compare two placements, use [`moonlet show`](../../../docs/getting-started.md), [`moonlet-cost`](../cost/README.md) or [`moonlet run --times`](../../../docs/comparing.md#where-the-time-goes). If something cannot be compiled yet, the compiler says what, and stops.

| What you want | Write | More |
|---|---|---|
| divide an axis over the chips of a node | `chip: ffn` | [Five minutes](#five-minutes) |
| divide two axes that are in different weights, as `head` and `ffn` | two lines, `chip: head` and `chip: ffn` | [Lines](#lines) |
| divide two axes of the same weight | `chip: (hidden:2 · ffn)` | [Lines](#lines) |
| divide over nodes and chips | `node,chip: ffn`, or a line for each level | [Lines](#lines) |
| put each block of layers on another node | `node: layer` | [Layers](#layers) |
| say what becomes of a value in the middle | `a → chip: h`, `k → whole` | [Dividing a value again](#dividing-a-value-again) |
| keep the pieces of a result, as for a cache | `chip: k.kv` | [Results that stay divided](#results-that-stay-divided) |
| know why the result communicates | `--stop-after divide` | [How communication is chosen](#how-communication-is-chosen) |

## Five minutes

A placement names the two files that it belongs to, and the function to place:

```console
$ cat examples/one-node.place.moonlet
use mlp.logical.moonlet
use one-node.topo.moonlet

place mlp on G:
  chip: ffn
```

The [model](examples/mlp.logical.moonlet) is written for one device ([README](../../frontend/logical/README.md)), and the [topology](examples/one-node.topo.moonlet) says which devices there are. The line reads: *divide this axis over these devices*. The rest follows from it:

```console
$ moonlet compile examples/one-node.place.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:6} f32 ^
  chip:ld2: load p_up ← ext → p_up : {hidden:6, ffn:16/chip} f32
  chip:ld3: load p_down ← ext → p_down : {ffn:16/chip, hidden:6} f32
  chip:m1: matmul x[tok, hidden], p_up[hidden, ffn/chip] contract=hidden → up : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
  chip:e1: silu up[tok, ffn/chip] → silu : {tok:8, ffn:16/chip} f32  after(chip:m1)
  chip:m2: matmul silu[tok, ffn/chip], p_down[ffn/chip, hidden] contract=ffn → down.p : {tok:8, hidden:6} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce down.p group=chip op=sum order=[0 1] → down : {tok:8, hidden:6} f32 ^  after(chip:m2)
  chip:e2: add x[tok, hidden], down[tok, hidden] → mlp : {tok:8, hidden:6} f32 ^  after(chip:ld1, nvswitch:ar1)
  return mlp
```

`-o <file>` writes it to a new file. `--stop-after divide` shows the program one step earlier: for every value, what a device has of it, and which rule says so. This is why there is an `all_reduce`:

```console
$ moonlet compile --stop-after divide examples/one-node.place.moonlet | grep -A 2 '^  down'
  down : {tok:8, hidden:6} f32 ^
      matmul silu[tok, ffn/chip], p_down[ffn/chip, hidden] contract=ffn
      ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
```

The system is written only if it [computes what the model says](#the-result-is-compared-with-the-model).

## Placements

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
| `ffn → (chip·node)` | Changes which level counts most when the pieces are numbered. If the axis has several parts of a level, they stay together. |
| `k, attention.v → whole` | These values are gathered after they are made, so every chip has all of them. |
| `k → chip: whole` | The same over the chips only. What the nodes divide stays. |
| `a → chip: h` | After `a` is made, it is divided along `h` over the chips, and not along what the chips divided before. |

- What no line names is not divided. `#` starts a comment. You can type `->` for `→`, and `*` for `·`.
- **Each axis has a line of its own**, also over the same level. A list with commas is only for axes of single inputs, such as `layers.up.ffn`.
- Two axes of one value cannot be divided over the same devices. Divide the devices among them: `chip: (ffn · hidden)`.
- **Every axis of the function that is placed needs a size**, also one that is not divided. Functions of the file that are not placed can leave sizes out.
- Every group of a level must have the same number of devices.

### Checking a placement

`moonlet show` only reads a placement, compares it with the model and the topology, and says how every input is divided. This one is for [two levels](examples/two-nodes.topo.moonlet):

```console
$ cat examples/two-nodes.place.moonlet
use mlp.logical.moonlet
use two-nodes.topo.moonlet

place model on G:
  node: layer  # the first node computes layers 0 to 2
  chip: (hidden:2 · ffn)
```

```console
$ moonlet show examples/two-nodes.place.moonlet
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

### Sizes that do not divide

- `ffn:32` over 3 chips is padded with zeros to 33, so that every piece has the same size: `ffn:32▹33/chip`. If a piece has only padding, there is a warning. Layers are never padded.
- Every device loads the whole axis, pads it and keeps its piece. A returned value loses its padding at the end, with `trim`.
- A padded axis can be summed after any instruction, because every backend leaves 0 in the padded cells of every result ([SPEC 3.3](../../../SPEC.md#33-compute-instructions-input-state--output-state)). `check_rules` tests a new instruction for that.
- With `dim tok: ..4096`, `tok` has at most 4096 entries. The program is compiled once, and `moonlet run` and executables find the size in the inputs when they start. If such an axis is divided, it is always padded: `tok:..4096▹×8/chip` to a multiple of 8. `moonlet same` for two systems and `moonlet run --times` still need a number ([SPEC 1.6](../../../SPEC.md#16-sizes-that-are-known-when-the-program-starts)).

### Mistakes

All mistakes that can be found are reported at once, with their lines:

```console
$ moonlet show examples/mistakes.place.moonlet
examples/mistakes.place.moonlet:5:9: there is no axis fnn in model
  | chip: fnn
  |       ^
  help: did you mean ffn?
examples/mistakes.place.moonlet:6:3: the topology has no level chipp to divide something over. It has node (2), chip (8)
  | chipp: hidden
  | ^
  help: did you mean chip?
examples/mistakes.place.moonlet:7:9: there are 3 sizes, but 2 times node to give layers to
  | node: layer (1·2·2)
  |       ^
examples/mistakes.place.moonlet:9:9: tok is divided twice
  | chip: tok
  |       ^
  help: to divide it over several levels, write them in one line: node,chip: tok
```

If a computation of the model is the reason, the error is in the logical file, with the calls that lead there. The lines of the placement that divide what it reads come after that:

```console
$ moonlet compile examples/heads.place.moonlet
examples/heads.logical.moonlet:4:10: heads: the placement does not fit flatten: hd is split, but head counts more and is not split into single cells, so a device would have several separate runs of cells, in 'joined = flatten x {head, hd → hidden}'
  | return flatten(x, head, hd -> hidden)
  |        ^
  help: divide head instead of hd
  in joined, called in line 7: return silu(joined(x))
  divided in examples/heads.place.moonlet:5: chip: hd
```

## What the compiler does

### How communication is chosen

The placement divides the inputs, and [single values](#dividing-a-value-again) if a line names them. What a device has of any other value follows from the rules of the instruction that makes it. `--stop-after divide` prints these rules in its last lines.

- If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read. This needs no communication.
- A partial sum is added up directly where it is made: `all_reduce`.
- Returned values are made whole at the end, with `all_gather`, unless a line [keeps them divided](#results-that-stay-divided).
- `rmsnorm` over a divided axis is done in parts: each device sums the squares of its piece (`sumsq`), the sums are added up (`all_reduce`), and with the result each device computes its own piece (`rmsnorm_apply`, with the same `eps`).
- If an instruction cannot read the pieces that the devices have, they are [gathered](#gathering-in-the-middle) directly before it.

The compiler knows no instruction by what it computes, so [one that you define](../../../docs/extending.md#an-instruction) works the same way. Write its `op` line [into the model](../../frontend/logical/README.md#operations-of-your-own), or add it to `Context::instructions` [in Rust](#in-rust). It can have parts like those of `rmsnorm`, with the `parts` of `ForTools`.

### Gathering in the middle

`softmax` needs all of the axis that it goes along. If it is divided, [the compiler](examples/scores.place.moonlet) gathers it and says so on standard error, with the bytes:

```console
$ moonlet compile examples/scores.place.moonlet -o scores.system.moonlet
examples/scores.logical.moonlet:4:10: note: scores: 'norm = softmax over hidden (x)' cannot read the pieces of x, so hidden is gathered over chip. Each chip receives 96 bytes and holds 192
  | return softmax(x, over=hidden)
  |        ^
  help: to write it in the placement: x → whole
  in norm, called in line 7: return x + norm(x)
```

The rule is: gather one operand if that is enough, and as little as makes the instruction possible, counted in the bytes that a device then has of it. Time is not estimated. So

- an axis that has to be whole is gathered, and the others stay divided. This also holds for an axis that `cut` or `join` goes along;
- of two operands that do not fit each other, the smaller one is gathered, and the right one if they have the same size. In attention that is divided by tokens, these are `k` and `v`, while `q` and the scores stay divided;
- an axis with only an upper bound counts with that;
- an operand is also gathered if the other one would need more padding than the IR can add. `flatten` can make such an axis: 6 heads of 3 cells over 4 chips are 24 cells with padding, and 18 cells are padded to 20.

A value is gathered once for all steps that read it in this way, and without its padding. It is not divided again, but a step whose other operand is divided reads only that piece. If this moves more than you want, divide another axis, or [say what becomes of the value](#dividing-a-value-again).

The compiler stops instead

- if an axis is taken apart or put together (`unflatten`, `flatten`) and a device would not have one run of the cells, because dividing the right one of these axes needs no communication;
- if the layers of a `repeat` do not give back values that are divided like those they get.

### Dividing a value again

A line with a value to the left of the arrow says how it is divided after it is made. It comes before the rules above. Here `softmax` over `h` and then over `tok` can both be divided:

```text
f(x : {tok:8, h:4}, w : {h, o:4}):        place f on G:
  a = softmax(x, over=h)                    chip: tok
  b = softmax(a, over=tok)                  a → chip: h
  return b *[h] w
```

```text
nvswitch:ag1: all_gather a group=chip axis=tok order=[0 1 2 3] → a.whole1 : {tok:8, h:4} f32 ^
chip:e2: softmax a.whole1[tok, h/chip] over=tok → b : {tok:8, h:4/chip} f32
```

- Everything that reads the value reads the changed one. If one of its readers cannot, it is [gathered](#gathering-in-the-middle) for that one.
- `whole` gathers over all levels. `a → chip: whole` and `a → chip: h` change only what the chips divide; what the nodes divide stays, and keeps its padding.
- If the pieces that stay are not next to each other, as with `node: whole` for an axis that `node,chip` divides, all of the axis is gathered first.
- **The name** is that in the logical file: an input, or the left side of a line. In a function that is called, the name of the function comes first, `attention.k`, and the line is about every call and every layer. A part of a line has no name, and a name that is used for several values does not say which, so give the value one in the model.
- The layers of a `repeat` still have to give back values that are divided like those they get.
- There is no `all_to_all` yet. Every chip gets all of the value, and then reads its piece.
- A line that changes nothing gets a warning.

### Results that stay divided

The next run would cut a gathered cache again. `chip: k.kv` for a returned value `k` says that the chips keep their pieces of `kv`:

```text
step(q : {kv:4, h:8}, kc : {kv, h}):      place step on G:
  kc = kc + q                               chip: kv
  y = silu(kc)                              chip: kc.new.kv
  return y, kc
```

```text
chip:e1: add kc[kv/chip, h], q[kv/chip, h] → kc.new : {kv:4/chip, h:8} f32
nvswitch:ag1: all_gather y.s group=chip axis=kv order=[0 1] → y : {kv:4, h:8} f32 ^
return y, kc.new
```

- **Which name?** After `return y`, also of a single value, it is `y`. After a formula, `return x + y`, it is the name of the function: `chip: step.kv`. The result itself is always [called like the function](#the-names-of-the-results) if it is the only one.
- `kc.new` is the result that is [called like the input](#the-names-of-the-results) `kc`. `chip: kc.kv` divides the input.
- The line divides nothing. If `kv` of the result is not divided over exactly these levels, the compiler stops. All other axes are gathered.
- `moonlet run` writes the pieces and also puts them together in `kc.new.npy`. Rename that file, and it is the next input. If the axis is padded, the file has the padding too, and is the next input as it is: the program pads this input by itself, and refuses a file whose added cells are not 0. This is not so for an axis with an upper bound: there a longer file is a longer input, so cut the padding off.

### Several levels and links

The order and the stages come from the topology, and `--stop-after divide` gives the reason for each.

- **Sums go from the inside out**: over the chips of a node first, then over the nodes.
- **Stages.** If `edge` lines join some devices of a level with faster links, these make their sums first, and the slower links add up the results. With `nvlink` between the chips 0 and 1 and between 2 and 3, a sum over 4 chips is `group=chip[{0 1}{2 3}]` on `nvlink`, and then `group=chip[{0 2}{1 3}]`. This needs a `bw` on the links. The IR has stages only for all devices of a level, so a sum over a part of it is one step over the link of the level.
- **An axis over several levels** is gathered with the digit that counts least first, so that each step joins neighbouring pieces. If there is a choice between axes, the inner level comes first.
- If the faster links join parts of different sizes, or not in the same way in every node, the compiler stops.

### Layers

`node: layer` gives every node a block of layers. What a layer computes, and the weights that only it reads, are then only on the devices of its node: `@node:0` in the type. The rest follows from who reads what:

- What is computed from the result of a layer is where that layer is. So the last node returns the value.
- What comes before the layers is where it is read. If several nodes read it, all devices load or compute it: a table that the first and the last step use, or a value that every layer needs.
- If a layer reads something that is only on another node, that node sends it: `send`, over the link of the outermost level in which the two differ. Each device sends its piece to the device with the same place in the other node.
- This also works for layers that were written out one by one.

`--stop-after locate` says for every value where it is and why, and what is sent. The compiler stops

- if a step outside of the layers needs results of two nodes, because the placement does not say which of them computes it;
- if something reads the weights of all layers at once;
- if the axes of two repeats are to be divided.

### Loops

With `--loops`, a `repeat` is written once, as a loop ([SPEC 1.7](../../../SPEC.md#17-loops-provisional)), and the file is shorter. There are three kinds, and a file can have all of them:

| `repeat` over | The line in the file | The tools |
|---|---|---|
| layers | `loop l:4 carry x@l=x → …` | accept it everywhere, and write it out again where they need to |
| tokens, if only the last value is used | the same with a counter, `S@l.count=…` | the same |
| tokens, with a value for each of them | the same with a counter, and results in pieces, `{tok:5/l, …}` | `moonlet build` and `moonlet-cost` refuse it, as *a loop over pieces*. All other commands accept it |

So for executables or estimated times of a model that returns something for each token, compile it without `--loops`. No option writes only the layers as a loop. Two files from the same model can be [compared](../../../docs/comparing.md#are-the-values-the-same).

#### Over layers

The layers have to be on the same devices. A placement that divides them over nodes gives one loop per node, with a `send` between them:

```text
chip:lp2: loop l:1..2 carry x@l=residual2@0.to1 → residual2@2 : {tok:4, hidden:16} f32 ^ @node:1  after(ib:sd1@0, chip:ld3, chip:ld4)
```

Each round loads its own weights. Written out again, which `moonlet split` does first, these are the same lines as without the option. Layers are written one by one, with a warning that says why, if a layer gives back what it gets, or if two `repeat`s read the same stack of weights. Layers that the logical file writes out one by one stay as they are.

#### Over tokens

A `repeat` over tokens reads its entries of values that are computed, and can give a value for each of them. For that, the loop counts its rounds:

```text
chip:lp1: loop l:5 carry s@l=s, s@l.count=last.start → last : {h:2} f32 ^, last.end : {} i32 ^, all : {tok:5, h:2} f32 ^  after(…)
  chip:e1@l: lookup last_mul[tok, h], s@l.count[] axis=tok → x@l : {h:2} f32 ^
  …
  chip:e5@l: mul last.ones1[tok/l], step_2@l[h] → step_2@l.all1 : {tok:5/l, h:2} f32  after(chip:e3@l)
  yield s_2@l, s@l.next, step_2@l.all1
```

`last.ones1` is 1 everywhere, and the product with it only adds the axis `tok`. The other axes can be divided.

- **No such loop** is written if `tok` is divided. If the `repeat` reads an input of the model directly, as in `repeat step over tok (S ; x)`, the tokens are written one by one, and a warning says so.
- **A loop with a value for each token is not written out again:** `moonlet split` leaves it in the program of every device. The compiler compares it with the rounds written out, so with very many rounds (more than 100000 lines) a warning says that it was not compared.

### The names of the results

A single value that is returned has the name of the function, here `mlp`, whatever the model calls it and however it is divided. So results of two placements can be compared, and `moonlet run` writes a file of the same name.

- If the function returns several values, `return y, k`, each has the name that a line of this function gives it. If a later line gives the name to something else, it does not count. So `return x + y, k` is refused: write `z = x + y` first.
- In layers, only the last one gives this name. The others give `<function of the layer>@0`, `@1` and so on.
- If another value of the model has the name of a result, it takes one that a result had.
- The names of inputs stay. A result with the name of an input has `.new` after it: next to an input `kc`, `return y, kc` gives `kc.new`, and next to an input with the name of the function a single result is `mlp.new`.
- If an input is returned, also through layers that give back what they get, the result has its name. Such an input cannot be divided: the whole value would need a second name.

### The result is compared with the model

`moonlet compile` writes a system only if it computes what the model says. It finds this out [without running anything](../../../docs/comparing.md#does-it-compute-what-the-model-says), with code that is not a part of the compiler ([`moonlet-same`](../same/README.md)).

- If the system computes something else, that is a mistake of the compiler. The message has the first line that is wrong, nothing is written, and the exit code is 1.
- If it cannot be told, there is a warning and the system is written.
- `--no-same` leaves the comparison out.

### Passes

```console
$ moonlet compile --list-passes
flatten: logical file → logical IR
conditions: logical IR → logical IR
divide: logical IR → divided IR
locate: divided IR → divided IR
loops: divided IR → divided IR
lower: divided IR → system IR
```

- `conditions` writes the `where` of a `rename` as instructions.
- `divide` says what every device has of each value.
- `locate` says which devices have it if the layers are divided, and what they send.
- `loops` says which layers become a loop.
- `lower` writes the instructions.

The comment at the top of each [pass](src/passes) has an example of the program before and after it.

| Option | |
|---|---|
| `--print-after <pass>`, `--print-after all` | shows the program on the way, on standard error |
| `--stop-after <pass>` | gives the program after this pass as the result |
| `--times` | says how long each pass and the comparison with the model take |
| `--threads <n>` | never changes the result, not a byte |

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

- **Three kinds of IR:** `Flat` (the model), `Divided` (what every device has) and `moonlet::System` (the file). A pass goes from one kind to the same or another one.
- **Passes of your own** go before or after one with a given name; if the kinds do not fit, this is an error. A pass is a type with the trait `Pass`, or only a function: `pass::from_fn("name", function)`. After every pass the result is checked. [`examples/drop-unread`](../../../examples/drop-unread) is a crate with such a pass.
- **A `Pipeline` does not compare the result with the model.** Call `moonlet_same::same` with what it gives.
- **`Placement::bind`** gives only the `Plan`, how a placement divides the inputs.
- **`Done::gathers`** has what was gathered, with the numbers.
- **`Failure::Problems`** has a `Mistake` for each problem: a `Problem`, and which of the two files it is in. A `Flat` that was not made from a text has no lines; then the message alone says which step it is.
- Nothing is global, inputs are never changed, and all types can go to other threads.
