# Moonlet

**Many small pieces, one orbit. A text that says how a model is divided over many devices, and the tools that check it before it runs.**

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

[Documents](#documents) · [Specification](SPEC.md)

The computation of the model stays as it is. Beside it you write how the devices are joined, and which axis is divided over which of them. Moonlet makes one text file from this, the *IR* (intermediate representation): the plan of who has which part of each value, and where the devices communicate.

When these decisions are buried in library calls, a wrong one often still runs and gives wrong numbers.

**It is for you if** you want to put a new model on several devices and decide yourself how it is divided, or if you have a machine of your own and want to write down how its devices are joined.

| Command | What it does for you |
|---|---|
| [`moonlet check`](docs/reading-the-ir.md#checking-a-file) | finds mistakes in the plan before it runs, such as a forgotten sum |
| [`moonlet why`](docs/reading-the-ir.md#why-a-line-communicates) | says why the devices have to communicate at a line |
| [`moonlet show`](docs/reading-the-ir.md#what-each-device-does) | shows what each device does: shapes, bytes, and with whom it communicates |
| [`moonlet follow`](docs/pytorch.md) | says whether a PyTorch program did what the plan says, from logs that the program writes |

**What it does not do:**

- It does not look for the best way to divide a model. You decide that.
- It knows no backward pass, so it cannot plan training.
- It does not read a model from PyTorch. You write the model as a short text or in Python.
- It has not been tried on a large model. The largest that has been run is SmolLM2-135M, on three processes of a CPU.

## An example

The input is three short files: the model, the *topology* (which devices there are, and what joins them) and the *placement* (divide the axis `ffn` over the chips). `*[hidden]` is a matrix product that sums over the axis `hidden`. To run this yourself, [install](#install) `moonlet` first.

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

The compiler works out the rest. These are the last steps of the plan:

```console
$ moonlet compile split-ffn.place.moonlet -o mlp.system.moonlet
$ grep -E ':m2:|:ar1:' mlp.system.moonlet
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
```

- `ffn/chip`: each chip has its own piece of `ffn`.
- `+chip`: each chip summed only over its piece, so the values of all chips still have to be added.
- `all_reduce … ^`: the links add them, and then every chip has the same whole value.

Why is the `all_reduce` there?

```console
$ moonlet why mlp.system.moonlet nvswitch:ar1 --place split-ffn.place.moonlet
nvswitch:ar1  all_reduce mlp.p → mlp  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m2 matmul sums over ffn (sum ffn), and ffn is split over chip
             m1 matmul, e1 silu keep ffn
             ld2 load up, ld3 load down read only the device's piece of ffn
  needed by  the result mlp must be the complete sum
  begins at  split-ffn.place.moonlet:5: chip: ffn
```

A program that forgets such a sum often still runs, with only a part of it on each chip. Here the line is taken out, and `check` finds that without running anything:

```console
$ sed '/all_reduce/d; s/return mlp/return mlp.p/' mlp.system.moonlet > forgotten.system.moonlet
$ moonlet check forgotten.system.moonlet | sed '$d'
forgotten.system.moonlet: 6 instructions, 1 violations, 0 notes
  violation RT4  (line 12): the returned value mlp.p is still a partial sum over chip where chip:m2 makes it: {tok:8, hidden:4} f32 +chip; return the result of all_reduce mlp.p group=chip op=sum order=[0 1] instead
```

And this is what the two chips do, with the sizes in bytes:

```console
$ moonlet show mlp.system.moonlet
mlp.system.moonlet: 2 devices, all do the same

         devices 0 1
load     3 values, 384
compute  3: matmul ×2, silu
ar1      all_reduce mlp  tok:8 hidden:4, 128  among 0 1
return   mlp

in all   nvswitch ×1, gives 128, gets 128
held     640, at m1
```

[Getting started](docs/getting-started.md) goes on from here: it runs the plan with one process for each chip, compares the result with NumPy, and tries other placements.

## Install

You need [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself. Moonlet is not on crates.io, so install it from a copy of this repository:

```bash
cargo install --locked --path crates/tools   # puts moonlet on your PATH
```

Without installing, write `cargo run -q --bin moonlet --` in place of `moonlet`. The commands in the documents start in the folder of the repository. A few use Python with NumPy to look at the results; Moonlet itself does not need it.

## Documents

| You want to | Read |
|---|---|
| know if your PyTorch code for several devices is right | [Checking your PyTorch code](docs/pytorch.md) |
| try it, from a model to a result | [Getting started](docs/getting-started.md) |
| understand an IR file, and the messages of `moonlet check` | [Reading the IR](docs/reading-the-ir.md) |
| run a program, one device of it, or make executables | [Running](docs/running.md) |
| know if a changed program computes the same, and what takes time | [Comparing](docs/comparing.md) |
| add an instruction, a kind of device or a compiler pass, or use the library | [Extending](docs/extending.md) |
| know what does not work yet | [Status and limits](docs/status.md) |
| write a model as text, or in Python | [Models](crates/frontend/logical/README.md), [Python](crates/frontend/python/README.md) |
| see a PyTorch module go all the way to two devices | [The MLP of a Llama layer](examples/llama-mlp/README.md) |
| divide the experts of a mixture, and see what each way of writing it costs | [A mixture of experts](examples/moe/README.md) |
| keep a memory divided over the devices from token to token | [Attention with a memory of fixed size](examples/linear-attention/README.md) |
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

Besides partial sums, `moonlet check` looks at padding, at whether each communication is on the right link, and at whether the values fit into a memory. `moonlet same` checks without running anything that a plan computes what its model says, but only for a model written for Moonlet.

## Status

This is an early version, and the format may change.

- **Works:** compiling a model for several levels of devices, checking, and running small programs on the CPU of one computer, with one process for each device.
- **Only an example:** [`examples/cuda`](examples/cuda/src/lib.rs) runs a program on one NVIDIA GPU, with [kernels that are compiled before](examples/cuda/kernels/README.md). Not every element type has all kernels, and several GPUs have not been tried.
- **Does not work:** there is no supported backend for GPUs or other hardware, and nothing runs over several computers. The CPU backend is not optimised. No large model has been run.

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
  utils/      small helpers that several crates share
```

[Extending](docs/extending.md#the-crates) says what each one does and which depends on which.

## Licence

Copyright The Moonlet Authors. Licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE).
