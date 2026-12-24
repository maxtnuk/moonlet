# Getting started

You have a model, and want to decide how to divide it over several devices. This page writes a small model, divides it over two chips, looks at what they send, and runs it. No PyTorch is needed. If you already have a program in PyTorch, read [Check a PyTorch layer, step by step](pytorch.md) instead.

You need `moonlet` ([install](install.md)), and Python with NumPy to look at the results. Start in the folder of the repository:

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
```

You write three files, and the compiler makes the fourth:

| Ending | Content |
|---|---|
| `.logical.moonlet` | the [model](#1-the-model): what is computed |
| `.topo.moonlet` | the [topology](#2-the-topology): which devices there are, and what joins them |
| `.place.moonlet` | the [placement](#3-the-placement): what is divided over which devices |
| `.system.moonlet` | the [plan](#4-the-plan): what every device does |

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

[All operations](models/operations.md) has more of them, such as `softmax` and `rmsnorm`. You can also write models [in Python](python.md). `moonlet check <file>` finds mistakes in a model before there is a placement.

## 2. The topology

```console
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
```

The things that compute are called `chip`. A `node` is two chips, joined by `nvswitch` links of 900 GB/s in each direction.

[Describe the devices](topologies.md) has other machines, with more levels.

## 3. The placement

A placement says which axis is divided over which level:

```console
$ cat split-ffn.place.moonlet
place mlp on G:
  chip: ffn
```

`chip: ffn` means: each chip gets a piece of `ffn`, in every input that has this axis. To divide two axes, write a line for each: attention needs `chip: head` and `chip: ffn`. `G` stands for the topology. [Placements](placements/lines.md) has all kinds of lines.

## 4. The plan

This folder has several topologies and placements for its model, so say which:

```console
$ moonlet compile . --topo two-chips --place split-ffn
.: model mlp, topology two-chips, placement split-ffn
output/split-ffn.two-chips.system.moonlet
$ sed -n '/^program/,$p' output/split-ffn.two-chips.system.moonlet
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

```console
$ moonlet show output/split-ffn.two-chips.system.moonlet --html mlp.html
mlp.html: open it in a browser
```

<!-- page: mlp.html at step 3 -->
![Both chips have all of x, and half of up, wide and down. Each gets a part of the last sum, mlp.p. The nvswitch links add the two parts, and both chips have the whole mlp.](images/two-chips.svg)

- **step 1**: `chip:m1` reads all of `x` and half of `up`, and makes half of `wide_dot`.
- **step 3**: `chip:m2` makes `mlp.p`. Stripes are a part of a sum.
- **step 4**: `nvswitch:ar1` adds the two parts, and both chips have the whole `mlp`.

The result has the name of the function for every placement. [Read a plan](plan.md) explains the rest of a plan, and [See a plan in a browser](plan/page.md) the rest of the page.

## 5. What each device does

```console
$ moonlet show output/split-ffn.two-chips.system.moonlet
output/split-ffn.two-chips.system.moonlet: 2 devices, all do the same

         devices 0 1
load     3 values, 384
compute  3: matmul ×2, silu
ar1      all_reduce mlp  tok:8 hidden:4, 128  among 0 1
return   mlp

in all   nvswitch ×1, gives 128, makes 128
held     640, at m1
```

Each chip loads 384 bytes and has at most 640 at once, and it takes part in one exchange, with 128 bytes before and after it. All numbers are for one device.

## 6. Run it

This starts one process for each device on this computer. The inputs are NumPy files with the whole values:

```console
$ moonlet run output/split-ffn.two-chips.system.moonlet --inputs inputs --results out
2 devices, one process each: 1956473 1956475
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> x, up, down = (np.load(f'inputs/{n}.npy') for n in ['x', 'up', 'down'])
> h = x @ up
> y = np.load('out/mlp.npy')
> print(y.shape, np.allclose(y, h / (1 + np.exp(-h)) @ down))"
(8, 4) True
```

## Next

- [Divide over several levels](placements/levels.md) goes on to four and eight chips, in nodes and racks.
- [Compare what two placements send](placements/compare.md) places this model on four cores.
- [Write a placement](placements.md) says what else a line can do, and [what the compiler says](placements/mistakes.md) if something is wrong.
- [Run a plan](running.md) has more about step 6. [`moonlet same`](comparing.md) says whether a plan that you changed by hand still computes the model.
- [A mixture of experts](../examples/moe/README.md) is a larger example of the same steps.
