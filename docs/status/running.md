# Limits of running

What `moonlet run` and `moonlet build` can do so far, and what has been run.

- **One computer, on the CPU.** There is no supported backend for other hardware, and executables are for the CPU too.
- **A GPU only as an example.** [`examples/cuda`](../../examples/cuda/src/lib.rs) is a device program for `moonlet run` that computes on an NVIDIA GPU.
  - It uses one GPU, the first, also for several devices: two have shared it.
  - It starts [kernels that were compiled before](../../examples/cuda/kernels/README.md), for one generation of GPUs. They are not in the repository; a script makes them.
  - There are kernels for all standard instructions, but not for all element types: `convert` goes only from `i32`, `bf16` and `f16` to `f32`, and from `f32` to `bf16` and `f16`. A program with an instruction without a kernel is refused before it starts.
  - The tests on GitHub have no GPU, so they do not check it.
- **What can run**: all compute instructions, but no `rename` with a range condition, and `all_reduce`, `all_gather`, `all_to_all`, `send` and `move`.
- **Only small programs have been run**, such as products, attention, pipelines and a normalisation, on up to 18 devices, and one small model: SmolLM2-135M with its weights, 12 tokens on three devices. Its results differ from those of PyTorch by at most 1.3e-4, where the largest is 28. No large model has been run. The [Llama 3 8B example](../../crates/frontend/logical/examples/llama3-8b.logical.moonlet), with small sizes, is only compiled: on two chips, to 1367 instructions, or to 66 with `--loops`.
- **A very small Qwen4 with random weights has been run too:** the text part of `transformers` 5.27.1 with 4 layers and 26,372 weights, on one and on two devices. Its 31 exchanges are those of the library's plan, in the same order and with the same bytes. The numbers agree within 7e-7, where the largest is 1.6, but only if both sides choose in the same way between equal scores in a `topk`. PyTorch promises no choice there, and the unchanged code gave the same numbers for 3 of 8 inputs. The run in PyTorch has not been compared with `moonlet follow`.
- **Computed in `f64`, stored in the element type.** `bf16`, `f16`, `f32`, `f64`, `i32` and `i64` can be run and built: each result is rounded once to its [element type](../../SPEC.md#38-element-types). So the last digits are not those of hardware that computes in `bf16` itself, and it is not faster. An input without an element type in the model is `f32`.
- **The CPU backend is not optimised.** The loops are plain, and a collective goes through one device. For two devices that multiply 1024 × 1024 matrices, five runs of each took 227–253 ms interpreted and 220–239 ms built. This is a rough figure, with process start and files included, from a computer that was busy with other work.
- **Communication and computing overlap only with [`--overlap`](../commands/run.md#details)**, on the CPU backend, without `memory` lines. Rounds of a loop overlap only [if it says so](../placements/loops.md#rounds-that-overlap).
- **A device that hangs without ending is not noticed.** The others wait for it, as they would for a long computation.
- **The CPU backend only imitates memories,** and [says so](../running/memories.md). A device of your own gets the sizes, and [keeps to them](../extending/device.md).

## Times

- **Measured times are those of one CPU,** with processes instead of chips and loopback instead of links.
- **Estimated times have been compared with measurements** on [two GPUs of one computer](../benchmarks/estimates.md), and on [one GPU and one CPU](../benchmarks/one-device.md), never with more devices or over a network. `moonlet-cost` does not read files with named programs.
