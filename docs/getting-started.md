# Getting started

Moonlet leaves the computation of a model as it is. Beside it you write how the devices are joined, and which axis is divided over which of them. From this it makes the plan of who has which part of each value, and where the devices communicate, and checks it before it runs. It does not look for the best way to divide a model, it knows no backward pass, and it has not been tried on a large model in use ([status and limits](status.md)).

This page goes from a small model to a result, one step at a time. You need `moonlet` ([install](../README.md#install)), and Python with NumPy to look at the numbers.

Start in the folder of the repository, and work in a copy of the example:

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
$ ls
grid.place.moonlet
grid.topo.moonlet
inputs
mlp.logical.moonlet
rack.place.moonlet
rack.topo.moonlet
split-ffn.place.moonlet
split-hidden.place.moonlet
two-chips.topo.moonlet
```

The ending of a name says what is in the file. People write the first three, and the compiler makes the fourth from them:

| Ending | Content |
|---|---|
| `.logical.moonlet` | the [model](#1-the-model) |
| `.topo.moonlet` | the [topology](#2-the-topology), i.e. the machine |
| `.place.moonlet` | the [placement](#3-the-placement) of the model on the machine |
| `.system.moonlet` | the [system IR](#4-compile): the program for all devices |

## 1. The model

A model is a function of tensors whose axes have names. It says nothing about devices:

```console
$ cat mlp.logical.moonlet
mlp(x : {tok:8, hidden:4}, up : {hidden, ffn:16}, down : {ffn, hidden}):
  wide = silu(x *[hidden] up)
  y = wide *[ffn] down
  return y
```

`x` has 8 × 4 cells. `*[hidden]` multiplies and sums over `hidden`, which is a matrix product here. An axis needs its size only once.

`moonlet logical` checks a model and prints it with one computation in each line:

```console
$ moonlet logical mlp.logical.moonlet
mlp(x : {tok:8, hidden:4} f32, up : {hidden:4, ffn:16} f32, down : {ffn:16, hidden:4} f32):
  wide_dot = x ·[hidden] up
  wide = silu(wide_dot)
  y = wide ·[ffn] down
  return y
```

More about models: [as text](../crates/frontend/logical/README.md), [in Python](../crates/frontend/python/README.md).

## 2. The topology

```console
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
```

A *level* is a kind of group in the machine. The first line says that the things that compute are called `chip`. The second says that a `node` is two chips, joined by `nvswitch` links of 900 GB/s in each direction. The number need not be whole: 1 Gb/s Ethernet is `eth bw=0.125`. `×` can be typed as `x`.

### The names are yours

Moonlet knows no kind of device or link: `chip`, `node` and `nvswitch` are only names that this file gives. Another machine has others:

```console
$ cat rack.topo.moonlet
level core device
level board = core × 2  bus bw=100
level rack = board × 2  cable bw=10
```

These are four cores on two boards. The same model runs there too, see [below](#7-is-the-result-the-same).

### Links without a switch

A level line like those above joins the members of a group through one switch, so that each can reach each in one step. Many machines join only neighbours. A word at the end of the line says how:

```console
$ cat grid.topo.moonlet
level core device
level row = core × 4  wire bw=100  ring
level grid = row × 2  wire bw=100  line
```

These are eight cores in two rows. The four cores of a row are a ring: each is joined with the next, and the last with the first. The cores at the same place of the two rows are a line: only next to each other. `full` joins each with each. A grid has a level for each of its directions, so communication along a row is over `core`, and across the rows over `row`. How to go round a ring is up to whatever runs the program; the program says only which devices take part ([SPEC 1.2](../SPEC.md#12-the-system-file)).

## 3. The placement

A *placement* says which axis is divided over which level. It also names the other two files, so it is the only one that you give to the compiler:

```console
$ cat split-ffn.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
```

`chip: ffn` means: each chip gets a piece of `ffn`, in every input that has this axis. `G` stands for the topology.

## 4. Compile

```console
$ moonlet compile split-ffn.place.moonlet -o split-ffn.system.moonlet
$ cat split-ffn.system.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4} f32 ^
  chip:ld2: load up ← ext → up : {hidden:4, ffn:16/chip} f32
  chip:ld3: load down ← ext → down : {ffn:16/chip, hidden:4} f32
  chip:m1: matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden → wide_dot : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
  chip:e1: silu wide_dot[tok, ffn/chip] → wide : {tok:8, ffn:16/chip} f32  after(chip:m1)
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
  return mlp
```

This is the IR of the whole system. Look at what stands after each `→`:

- `up` and `down` are divided, `ffn:16/chip`: each chip loads 8 of the 16 entries. `x` has no `ffn`, so each chip has all of it, `^`.
- `silu` works on each cell alone, so `wide` stays divided.
- The result has the name of the function, `mlp`, for every placement. The model calls it `y`.
- `m2` sums over `ffn`, but each chip has only half of it. What it makes, `mlp.p`, is a *partial sum*, `+chip`.
- So the compiler adds the `all_reduce`, which adds the two halves.

[Reading the IR](reading-the-ir.md) explains the whole notation.

## 5. Run

`moonlet split` writes one program for each device, and `moonlet run` starts one process for each:

```console
$ moonlet split split-ffn.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ moonlet run parts --inputs inputs --results out
2 devices, one process each: 3209587 3209589
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
```

The inputs are NumPy files with whole values, one for each input of the model. Each process reads its own piece. Compare the result with the model computed by NumPy, undivided:

```console
$ python3 -c "
> import numpy as np
> x, up, down = (np.load(f'inputs/{n}.npy') for n in ['x', 'up', 'down'])
> h = x @ up
> y = np.load('out/mlp.npy')
> print(y.shape, np.allclose(y, h / (1 + np.exp(-h)) @ down))"
(8, 4) True
```

[Running](running.md) has the rest: one device alone, executables, other kinds of devices.

## 6. Another placement

The other placement divides `hidden` instead. The model and the topology stay as they are:

```console
$ diff split-ffn.place.moonlet split-hidden.place.moonlet
5c5
<   chip: ffn
---
>   chip: hidden
$ moonlet compile split-hidden.place.moonlet -o split-hidden.system.moonlet
$ grep '  nvswitch:' split-ffn.system.moonlet
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
$ grep '  nvswitch:' split-hidden.system.moonlet
  nvswitch:ar1: all_reduce wide_dot.p group=chip op=sum order=[0 1] → wide_dot : {tok:8, ffn:16} f32 ^  after(chip:m1)
  nvswitch:ag1: all_gather mlp.s group=chip axis=hidden order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
```

Now the chips communicate twice:

- The first product sums over `hidden`, so it is the partial sum now. It must be added up **before** `silu`: `silu(a) + silu(b)` is not `silu(a + b)`. This sum has 8 × 16 cells, not 8 × 4.
- At the end each chip has a piece of the result. `all_gather` puts the pieces together.

To see the reason for each step, run `moonlet compile --stop-after divide split-hidden.place.moonlet`.

## 7. Is the result the same?

`moonlet compare` runs both files with the same inputs:

```console
$ moonlet compare split-ffn.system.moonlet split-hidden.system.moonlet --inputs inputs | sed '$d'
same
  largest difference 1.1920928955078125e-7 at mlp[tok 1, hidden 1]: reference 1.5240802764892578, changed 1.5240803956985474; allowed 8.078556622107296e-5
```

The numbers were added in another order, so the last digit can differ. That is rounding and not a mistake. [Comparing](comparing.md) says what counts as the same.

The four cores with [names of their own](#the-names-are-yours) give the same result. Each board takes half of `tok`, and each of its cores half of `ffn`:

```console
$ tail -n 3 rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile rack.place.moonlet -o rack.system.moonlet
$ grep -E '  (bus|cable):' rack.system.moonlet
  bus:ar1: all_reduce mlp.p group=core op=sum order=[0 1] → mlp.s : {tok:8/board, hidden:4} f32 ^core  after(core:m2)
  cable:ag1: all_gather mlp.s group=board axis=tok order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(bus:ar1)
$ moonlet compare split-ffn.system.moonlet rack.system.moonlet --inputs inputs | sed '$d'
same
  largest difference 0.0 at mlp[tok 0, hidden 0]: reference 0.43264737725257874, changed 0.43264737725257874; allowed 8.078556622107296e-5, all bits are equal
```

The [grid](#links-without-a-switch) with the same lines: a sum within each row, and the halves of `tok` from the two rows:

```console
$ tail -n 2 grid.place.moonlet
  row: tok
  core: ffn
$ moonlet compile grid.place.moonlet -o grid.system.moonlet
$ grep -E '  wire:' grid.system.moonlet
  wire:ar1: all_reduce mlp.p group=core op=sum order=[0 1 2 3] → mlp.s : {tok:8/row, hidden:4} f32 ^core  after(core:m2)
  wire:ag1: all_gather mlp.s group=row axis=tok order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(wire:ar1)
$ moonlet compare split-ffn.system.moonlet grid.system.moonlet --inputs inputs | sed '$d'
same
  largest difference 1.1920928955078125e-7 at mlp[tok 1, hidden 1]: reference 1.5240802764892578, changed 1.5240803956985474; allowed 8.078556622107296e-5
```

## 8. Mistakes

A placement with a name that does not exist:

```console
$ sed 's/chip: ffn/chip: fnn/' split-ffn.place.moonlet > typo.place.moonlet
$ moonlet compile typo.place.moonlet
typo.place.moonlet:5:9: there is no axis fnn in mlp
  | chip: fnn
  |       ^
  help: did you mean ffn?
```

This one is no mistake, but it costs something. `softmax` over `ffn` needs all of `ffn`, and each chip has only a piece, so the compiler gathers it and says how many bytes that is:

```console
$ sed 's/silu(x \*\[hidden\] up)/softmax(x *[hidden] up, over=ffn)/' mlp.logical.moonlet > softmax.logical.moonlet
$ sed 's/mlp.logical/softmax.logical/' split-ffn.place.moonlet > softmax.place.moonlet
$ moonlet compile softmax.place.moonlet -o softmax.system.moonlet
softmax.logical.moonlet:2:10: note: mlp: 'wide = softmax over ffn (wide_dot)' cannot read the pieces of wide_dot, so ffn is gathered over chip. Each chip receives 256 bytes and holds 512
  | wide = softmax(x *[hidden] up, over=ffn)
  |        ^
```

The compiler looks for no better placement. If this is too much, divide another axis, or [divide the value again](../crates/compiler/compile/README.md#dividing-a-value-again).

## All commands

| Command | Purpose |
|---|---|
| `moonlet logical` | check a model, and print it with one computation in each line ([more](../crates/frontend/logical/README.md)) |
| `moonlet compile` | make an IR file from a model, a topology and a placement ([more](../crates/compiler/compile/README.md)) |
| `moonlet check` | check IR files ([more](reading-the-ir.md#checking-a-file)) |
| `moonlet show` | print what each device does: shapes, bytes, memory, and with whom it communicates ([more](reading-the-ir.md#what-each-device-does)) |
| `moonlet why` | say why a line communicates: what the value is like before it, what made it so, and who needs it to be different ([more](reading-the-ir.md#why-a-line-communicates)) |
| `moonlet topo` | print a topology file in canonical form, with its levels and binaries ([more](../SPEC.md#12-the-system-file)) |
| `moonlet split`, `moonlet join` | write one program per device, and check that such programs join back to the IR file ([more](running.md#one-program-per-device)) |
| `moonlet run` | run such programs, one process per device, or one device alone ([more](running.md#running-the-programs)) |
| `moonlet build` | make an executable from each such program ([more](running.md#executables)) |
| `moonlet compare` | run a changed IR file and its reference, and compare the results ([more](comparing.md)) |
| `moonlet same` | check without running anything that an IR file computes what its model says ([more](comparing.md#does-it-compute-what-the-model-says)) |
| `moonlet follow` | compare the logs of a PyTorch program with an IR file ([more](comparing.md#did-a-pytorch-program-do-what-the-ir-says)) |
| `moonlet time` | measure how long each instruction takes, on this computer ([more](comparing.md#where-the-time-goes)) |
| `moonlet-cost` | count bytes, multiplications and links per instruction, and estimate times with a model that you supply ([more](../crates/compiler/cost/README.md)) |

`moonlet-cost` is a program of its own: `cargo install --locked --path crates/compiler/cost`.
