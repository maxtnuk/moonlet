# Getting started

You have a model, and want to decide how to divide it over several devices. This page writes a small model, divides it in two ways, looks at what each way sends, and runs it. No PyTorch is needed. If you already have a program in PyTorch, read [Checking your PyTorch code](pytorch.md) instead.

You need `moonlet` ([install](../README.md#install)), and Python with NumPy to look at the results. Start in the folder of the repository:

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
```

You write three files, and the compiler makes the fourth:

| Ending | Content |
|---|---|
| `.logical.moonlet` | the [model](#1-the-model): what is computed |
| `.topo.moonlet` | the [topology](#2-the-topology): which devices there are, and what joins them |
| `.place.moonlet` | the [placement](#3-the-placement): what is divided over which devices |
| `.system.moonlet` | the [plan](#4-the-plan), also called the system IR: what every device does |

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

[Models as text](../crates/frontend/logical/README.md) has all operations, such as `softmax` and `rmsnorm`. You can also write models [in Python](../crates/frontend/python/README.md). `moonlet check <file>` finds mistakes in a model before there is a placement.

## 2. The topology

```console
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
```

The things that compute are called `chip`. A `node` is two chips, joined by `nvswitch` links of 900 GB/s in each direction.

### The names are yours

Moonlet knows no kind of device or link: `chip`, `node` and `nvswitch` are only names that this file gives. Another machine has others, and more levels. These are four cores on two boards, and the link between the boards is slow:

```console
$ cat rack.topo.moonlet
level core device
level board = core × 2  bus bw=100
level rack = board × 2  cable bw=10
```

A level like these goes through a switch, so each member can reach each other one directly. With `ring`, `line` or `full` at the end of the line, the members are joined [without a switch](../SPEC.md#12-the-system-file), as in [`grid.topo.moonlet`](../examples/small-mlp/grid.topo.moonlet).

## 3. The placement

A placement names the other two files, and says which axis is divided over which level:

```console
$ cat split-ffn.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
```

`chip: ffn` means: each chip gets a piece of `ffn`, in every input that has this axis. To divide two axes, write a line for each: attention needs `chip: head` and `chip: ffn`. `G` stands for the topology. [Placements](../crates/compiler/compile/README.md#lines) has all kinds of lines.

## 4. The plan

```console
$ moonlet compile split-ffn.place.moonlet -o split-ffn.system.moonlet
$ sed -n '/^program/,$p' split-ffn.system.moonlet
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

Each line says who does it, what it does, and after the last `→` the value that it makes. Look at the marks there:

- `ffn:16/chip`: divided. Each chip has 8 of the 16 entries.
- `^`: every chip has the same whole value. `x` has no `ffn`, so it is not divided.
- `+chip`: a *partial sum*. `m2` sums over `ffn`, but each chip has only half of it.
- So the compiler adds the `all_reduce`, which adds the two halves.

The result has the name of the function, `mlp`, for every placement. [Reading the IR](reading-the-ir.md) explains the rest.

## 5. What each device does

```console
$ moonlet show split-ffn.system.moonlet
split-ffn.system.moonlet: 2 devices, all do the same

         devices 0 1
load     3 values, 384
compute  3: matmul ×2, silu
ar1      all_reduce mlp  tok:8 hidden:4, 128  among 0 1
return   mlp

in all   nvswitch ×1, gives 128, gets 128
held     640, at m1
```

Each chip loads 384 bytes and has at most 640 at once, and one exchange gives 128 bytes to the link. All numbers are for one device.

## 6. Another placement

This one is for the four cores. Each board takes half of `tok`, and each of its cores half of `ffn`:

```console
$ tail -n 3 rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile rack.place.moonlet -o rack.system.moonlet
$ moonlet show rack.system.moonlet
rack.system.moonlet: 4 devices, all do the same

         devices 0-3
load     3 values, 320
compute  3: matmul ×2, silu
ar1      all_reduce mlp.s  tok:4(8) hidden:4, 64  among 0 1, 2 3
ag1      all_gather mlp  tok:8 hidden:4, gives 64, gets 128  among 0 2, 1 3
return   mlp

in all   bus ×1, gives 64, gets 64  cable ×1, gives 64, gets 128
held     448, at m1
```

Now there are two exchanges. The `all_reduce` stays on a board. Only the `all_gather` uses the slow `cable`, because each board has half of the result: a core gives its 64 bytes and has 128 after it, its own 64 included. So for the four cores together, 4 × 64 = 256 bytes go into the cables. The two cores of a board share its cable: `bw` is the speed of one cable in one direction, and not that of each core.

In an `all_reduce` between two devices, each sends its whole value once, the bytes that it `gives`. With more devices it depends on the algorithm, and [`moonlet-cost`](../crates/compiler/cost/README.md) has the formulas.

If the next step can work with the halves, the last exchange is not needed. A line in the placement [keeps the result divided](../crates/compiler/compile/README.md#results-that-stay-divided).

- [`moonlet show`](reading-the-ir.md#why-a-line-communicates) with the name of a line says why a line communicates, and which line of the placement asked for it.
- [`moonlet-cost`](../crates/compiler/cost/README.md) estimates times from the bytes, with numbers for your hardware that you supply.
- Moonlet does not say which placement is better. You decide that.

## 7. Is it still the same model?

`moonlet compile` has already checked that: it compares every plan with the model, without running anything. If they differ, it stops, and if it cannot tell, it warns. `moonlet same` does it for a plan that you have [changed by hand](comparing.md#does-it-compute-what-the-model-says):

```console
$ moonlet same rack.place.moonlet rack.system.moonlet
same
```

You can also run it on this computer, with one process for each device. The inputs are NumPy files with the whole values:

```console
$ moonlet split rack.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ moonlet run parts --inputs inputs --results out
4 devices, one process each: 1956473 1956475 1956476 1956477
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> x, up, down = (np.load(f'inputs/{n}.npy') for n in ['x', 'up', 'down'])
> h = x @ up
> y = np.load('out/mlp.npy')
> print(y.shape, np.allclose(y, h / (1 + np.exp(-h)) @ down))"
(8, 4) True
```

[Running](running.md) has more about this, and [`moonlet compare`](comparing.md) runs two plans with the same inputs and compares the results.

## 8. What the compiler tells you

A name that does not exist:

```console
$ sed 's/chip: ffn/chip: fnn/' split-ffn.place.moonlet > typo.place.moonlet
$ moonlet compile typo.place.moonlet
typo.place.moonlet:5:9: there is no axis fnn in mlp
  | chip: fnn
  |       ^
  help: did you mean ffn?
```

The next one is no mistake, but it costs something. `softmax` over `ffn` needs all of `ffn`, and each chip has only a piece. So the compiler gathers it, and says how many bytes that is:

```console
$ sed 's/silu(x \*\[hidden\] up)/softmax(x *[hidden] up, over=ffn)/' mlp.logical.moonlet > softmax.logical.moonlet
$ sed 's/mlp.logical/softmax.logical/' split-ffn.place.moonlet > softmax.place.moonlet
$ moonlet compile softmax.place.moonlet -o softmax.system.moonlet
softmax.logical.moonlet:2:10: note: mlp: 'wide = softmax over ffn (wide_dot)' cannot read the pieces of wide_dot, so ffn is gathered over chip. Each chip receives 256 bytes and holds 512
  | wide = softmax(x *[hidden] up, over=ffn)
  |        ^
```

If that is too much, divide another axis, or [divide the value again](../crates/compiler/compile/README.md#dividing-a-value-again).

The [tools reference](tools-reference.md#all-commands) lists all commands. [A mixture of experts](../examples/moe/README.md) is a larger example of the same steps.
