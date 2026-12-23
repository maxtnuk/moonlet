# Moonlet

**Many small pieces, one orbit. An IR and a compiler for programs split across many devices.**

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

[한국어](README.ko.md) · [Documents](#documents) · [Specification](SPEC.md)

You write a model for one device, and say how it is divided over many. Moonlet makes one program for each device, with the communication between them, and can run these programs on your computer.

In between is a text file, the *IR* (intermediate representation). For every value it says which part each device has, and for every step what it waits for. `moonlet check` finds mistakes in it, such as a forgotten sum, without running anything. When these decisions are buried in library calls, a wrong one often still runs and gives wrong numbers.

## An example

The input is three short files. The model multiplies, applies `silu`, and multiplies again. `*[hidden]` is a matrix product that sums over the axis `hidden`. To run this yourself, [install](#install) `moonlet` first.

```console
$ cp -r examples/small-mlp first-look && cd first-look
$ cat mlp.logical.moonlet
mlp(x : {tok:8, hidden:4}, up : {hidden, ffn:16}, down : {ffn, hidden}):
  wide = silu(x *[hidden] up)
  y = wide *[ffn] down
  return y
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
$ cat split-ffn.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
```

The second file is the *topology*: which devices there are, and what joins them. The third is the *placement*: divide the axis `ffn` over the chips. The compiler works out the rest. These are the last steps of what it writes:

```console
$ moonlet compile split-ffn.place.moonlet -o mlp.system.moonlet
$ grep -E ':m2:|:ar1:' mlp.system.moonlet
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
```

- `ffn/chip`: each chip has its own piece of `ffn`.
- `+chip`: each chip summed only over its piece, so the values of all chips still have to be added.
- `all_reduce … ^`: the links add them, and then every chip has the same whole value.

`moonlet show` says the same from the side of one device: the real shapes, with the whole size in parentheses, the bytes that it holds, and with whom it communicates.

```console
$ moonlet show --device 1 mlp.system.moonlet
device 1  chip:1      7 steps, the same on devices 0 1
its cells: ffn 8..15 of 16
step              from     makes     shape here(whole)   bytes  held
ld1   load                 x         tok:8 hidden:4        128   128
ld2   load                 up        hidden:4 ffn:8(16)    128   256
ld3   load                 down      ffn:8(16) hidden:4    128   384
m1    matmul      ld1 ld2  wide_dot  tok:8 ffn:8(16)       256   640
e1    silu        m1       wide      tok:8 ffn:8(16)       256   640
m2    matmul      e1 ld3   mlp.p     tok:8 hidden:4        128   512
ar1   all_reduce  m2       mlp       tok:8 hidden:4        128   256
      └ with 0, over nvswitch
returns mlp
most held: 640, at m1: wide_dot 256, x 128, up 128, down 128
```

Now run it, with one process for each chip, and compare with NumPy, which computes the model undivided:

```console
$ moonlet split mlp.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ moonlet run parts --inputs inputs --results out
2 devices, one process each: 3209587 3209589
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> x, up, down = (np.load(f'inputs/{n}.npy') for n in ['x', 'up', 'down'])
> h = x @ up
> print(np.allclose(np.load('out/mlp.npy'), h / (1 + np.exp(-h)) @ down))"
True
```

[Getting started](docs/getting-started.md) does this step by step, with another placement and with mistakes.

## Install

You need [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself. Moonlet is not on crates.io, so install it from a copy of this repository:

```bash
cargo install --locked --path crates/tools   # puts moonlet on your PATH
```

Without installing, write `cargo run -q --bin moonlet --` in place of `moonlet`. The commands in the documents start in the folder of the repository. A few use Python with NumPy to look at the results; Moonlet itself does not need it.

## Documents

| You want to | Read |
|---|---|
| try it, from a model to a result | [Getting started](docs/getting-started.md) |
| understand an IR file, and the messages of `moonlet check` | [Reading the IR](docs/reading-the-ir.md) |
| run a program, one device of it, or make executables | [Running](docs/running.md) |
| know if a changed program computes the same, and what takes time | [Comparing](docs/comparing.md) |
| add an instruction, a kind of device or a compiler pass, or use the library | [Extending](docs/extending.md) |
| know what does not work yet | [Status and limits](docs/status.md) |
| write a model as text, or in Python | [Models](crates/frontend/logical/README.md), [Python](crates/frontend/python/README.md) |
| write a placement, and know what the compiler does with it | [Placements](crates/compiler/compile/README.md) |
| count bytes and estimate times | [Cost](crates/compiler/cost/README.md) |
| look up the files and options of the tools | [Tools reference](docs/tools-reference.md) |
| look up the exact rules of the IR | [Specification](SPEC.md) |

## Other tools

Most ideas in Moonlet are not new. [Shardy](https://github.com/openxla/shardy/blob/main/docs/sharding_representation.md#unreduced-axes) and [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md#placement-restrictions) mark partial sums, [PartIR](https://arxiv.org/abs/2401.11202) keeps the placement apart from the model, and the IRs of [Shardy](https://github.com/openxla/shardy/blob/main/docs/compiler_api.md#explicit-reshards-collectives-and-unreduced-axes) and [DistIR](https://arxiv.org/abs/2111.05426) show communication. Which tool fits depends on what you want to do:

| You want to | Look at |
|---|---|
| divide a program in JAX or PyTorch | [Shardy](https://github.com/openxla/shardy#status), the default in JAX, or [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md) in PyTorch |
| check PyTorch training code, with its gradients | [spmd_types](https://github.com/meta-pytorch/spmd_types) |
| verify that a divided model computes the same as the original | [TrainVerify](https://arxiv.org/abs/2506.15961), [Scalify](https://arxiv.org/abs/2509.10694) |
| have a good placement found for you | [PartIR](https://arxiv.org/abs/2401.11202), [DistIR](https://arxiv.org/abs/2111.05426) |
| read, change and check the divided program itself, as a short text | Moonlet |

Moonlet puts the machine and the program into one text file: levels, links and memories, and every step with its communication. `moonlet check` needs only this file. Besides partial sums, it checks padding, whether each communication is on the right link, and whether the values fit into a memory. If something is wrong, it names the rule and the line, and changes nothing.

It does not prove that two programs are equal: `moonlet compare` runs both on inputs that you choose. There is no training, and it does not read existing PyTorch or JAX code.

## Status

This is an early version, and the format may change.

- **Works:** compiling a model for several levels of devices, checking, and running small programs on the CPU of one computer, with one process for each device.
- **Does not work:** there is no backend for GPUs or other hardware, nothing runs over several computers, and nothing is optimised. No transformer has been run yet, only compiled.
- **On purpose:** the compiler does what the placement says. It does not look for a better one.

[Status and limits](docs/status.md) has the whole list.

## Crates

```text
crates/
  moonlet/    the IR: types, parser, printer, topology, verifier
  frontend/   writing a model, and reading it: logical, python
  compiler/   making the programs of the devices: compile, split, cost
  runtime/    the process of a device: runtime, device, tcp
  backend/    computing on one kind of device: cpu, codegen
  tools/      the command moonlet
```

[Extending](docs/extending.md#the-crates) says what each one does and which depends on which.

## Licence

Copyright The Moonlet Authors. Licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE).
