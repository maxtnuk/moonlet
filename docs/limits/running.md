# Limits of running, and times

What `moonlet run`, `moonlet build` and `plan.start` cannot do, and what a time does not say. What has been run is under [Status](../status.md#running-plans).

- **One computer, on the CPU.** There is no supported backend for other hardware, and executables are for the CPU too.
- **What can run**: all compute instructions, but no `rename` with a range condition, and `all_reduce`, `all_gather`, `all_to_all`, `send` and `move`. `switch_reduce` cannot: no process stands for a switch.
- **What cannot be built**: a [loop over pieces or with a value for each token](../running/memories.md#loops-over-pieces-and-tokens). An instruction that somebody else adds with `moonlet_codegen::Emitters` cannot have an axis with an upper bound.
- **Computed in `f64`, stored in the element type.** `bf16`, `f16`, `f32`, `f64`, `i32` and `i64` can be run and built: each result is rounded once to its [element type](../../SPEC.md#37-element-types). So the last digits are not those of hardware that computes in `bf16` itself, and it is not faster. An input without an element type is `f32`, if `Model` got no [`default_dtype`](../models/types.md#one-type-for-the-rest).
- **The CPU backend is not optimised.** The loops are plain, and a collective goes through one device. For two devices that multiply 1024 × 1024 matrices, five runs of each took 227–253 ms interpreted and 220–239 ms built. This is a rough figure, with process start and files included, from a computer that was busy with other work.
- **Communication and computing overlap only with [`--overlap`](../commands/run.md#with---overlap)**, on the CPU backend. Rounds of a loop overlap only [if it says so](../placements/loops.md#rounds-that-overlap).
- **A device that hangs without ending is not noticed.** The others wait for it, as they would for a long computation.
- **The CPU backend only imitates memories,** and [says so](../running/memories.md). A device of your own gets the sizes, and [keeps to them](../extending/device.md).

## A GPU

[`examples/cuda`](../../examples/cuda/src/lib.rs) is a device program for `moonlet run` that computes on an NVIDIA GPU.

- It uses one GPU, the first, also for several devices: two have shared it.
- It starts [kernels that were compiled before](../../examples/cuda/kernels/README.md), for one generation of GPUs. They are not in the repository; a script makes them.
- There are kernels for all standard instructions, but not for all element types: `convert` goes only from `i32`, `bf16` and `f16` to `f32`, and from `f32` to `bf16` and `f16`. A program with an instruction without a kernel is refused before it starts.

## Times

- **Measured times are those of one CPU,** with processes instead of chips and loopback instead of links. [Executables](../commands/build.md) and other device programs are not timed.
- **`moonlet-cost` does not read files with named programs.**

An estimate [with overlap](../cost/overlap.md) leaves this out:

- **Putting together the results of the rounds** takes no time. Written out, `cut` and `join` do.
- **The devices are never late.** The times of the single lines are [estimates](../benchmarks/one-device.md), and the overlap is counted from them. One plan of 8 parts, in two orders, was run on 4 devices with messages that took a fixed time, and counted from the measured times of its lines. If computing took a fixed time too, 41 % and 93 % was hidden, and 44 % and 94 % counted. If the CPU computed, only 25 % and 64 %, and 44 % and 93 % counted: devices that share a computer drift apart, and wait for the slowest.
- **Computing and communicating slow each other down** if they use the same memory. In the estimate they do not, and neither do devices that share a memory.
- **A communication that crosses two kinds of links** is only in the lane of its own kind.
