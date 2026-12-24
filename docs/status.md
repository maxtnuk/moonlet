# Status and limits

This is an early version. What does not work is listed here, by part.

## The format

- **It may change** in any release.
- **Provisional first steps** are the line `split chip = chip⟨4⟩ × chip⟨2⟩`, which uses one level as several digits ([SPEC 1.3](../SPEC.md#13-one-level-used-as-several-digits-provisional)), several programs in one file ([1.4](../SPEC.md#14-several-programs-in-one-file-provisional)), `op` lines ([1.5](../SPEC.md#15-instructions-that-a-file-defines-provisional)), loops ([1.7](../SPEC.md#17-loops-provisional)), the memory of a device ([3.10](../SPEC.md#310-memory-provisional)), and the files of `moonlet split` ([tools reference](tools-reference.md#device-programs)).
- **10 questions are open** ([SPEC 6](../SPEC.md#6-open-questions)).
- **The instruction set** covers what was needed for transformer inference: [compute instructions](../SPEC.md#33-compute-instructions-input-state--output-state), [communication](../SPEC.md#34-communication-instructions), `move` between programs, and `loop` for repeated layers, for tokens that change a state one after the other, and for going through a value piece by piece.
- **A mixture of experts** computes every token in every expert, and `topk` chooses what counts. To compute only the chosen experts takes an instruction of your own.
- **A KV cache** is an input and a result: `update` writes new entries, and the new cache is returned. It leaves and enters a program as a file, or [stays on the devices](../crates/runtime/device/README.md#devices-that-stay) of a [Python](../crates/frontend/python/README.md#running-it-for-every-token) or Rust program that runs it once for every token.
- **Convolution and pooling** are written with [`window`](../crates/frontend/logical/README.md#windows), which copies: one of 3 × 3 is 9 times as large as its value.
- **No training.** There are no backward passes, gradients, losses or optimizers, in a model or in the IR.
- **More instructions** [can be added](extending.md#an-instruction), also for communication, but the `moonlet` command reads only those that an `op` line can define.

## The compiler

- **It looks for no better placement.** It does what the placement says, or says why it cannot.
- **It gathers in the middle of a program by a fixed rule**, and says so with the bytes ([more](../crates/compiler/compile/README.md#gathering-in-the-middle)). A placement can say it for single values: `k → whole`, `k → chip: whole` over one level, or `a → chip: h` to divide a value again. There is no `all_to_all`: every device first gets all of the value. It does not exchange only the edges of a divided image or sequence for a `window` either: every device gets all windows.
- **Every group of a level must have the same number of devices.**
- **It does not say how to go round a ring.** A level is joined through a switch, or, with `ring`, `line` or `full` at the end of its line, only between neighbours or each with each ([SPEC 1.2](../SPEC.md#12-the-system-file)). A grid is a level for each direction. Faster links that join equal parts of a level are used first, in stages. The program says which devices take part, not in which order they pass the data on; that is up to whatever runs it. Links that are neither of these, such as a twisted torus, can be written with `edge` lines that replace those of the level, but only with another name: then `moonlet compile` stops where the devices must communicate.
- **Returned values are gathered**, unless a line of the placement [keeps them divided](../crates/compiler/compile/README.md#results-that-stay-divided). `moonlet run` writes them as files either way.
- The [Llama 3 8B example](../crates/frontend/logical/examples/llama3-8b.logical.moonlet), which has small sizes, with `ffn` divided over two chips, compiles to 1367 instructions without violations, or to 66 with `--loops`. No test runs it.
- **An axis with an upper bound** (`dim tok: ..4096`, [SPEC 1.6](../SPEC.md#16-sizes-that-are-known-when-the-program-starts)) works in `moonlet run` and `build`, but not yet in `compare` and `run --times`. It cannot be an axis of weights or layers, or be taken apart, put together with others, cut into halves or read at one entry.
- **Layers are written one by one** unless `--loops` is given, and the tools write loops over layers out again before they split or count ([more](../crates/compiler/compile/README.md#loops)).
- **A `repeat` over tokens** becomes a loop with `--loops` too, but [not every one](../crates/compiler/compile/README.md#loops). If it gives a value for each token, `moonlet build` and `moonlet-cost` refuse it so far. Without `--loops` they accept the program.
- **It writes no loops that go through a large value piece by piece,** to save memory. They can be written by hand, checked, run and compared, but `moonlet build` and `moonlet-cost` refuse them so far ([more](reading-the-ir.md#piece-by-piece)).
- **It leaves every value in the default memory** and writes no `copy`. If the topology says that an instruction is computed only in another one, it stops.

## The verifier

- **It checks consistency, not intent.** It does not notice `mul` where `add` was meant, because the types are the same ([SPEC 4](../SPEC.md#4-what-can-be-judged-and-by-what)). [`moonlet same`](comparing.md#does-it-compute-what-the-model-says) can, if there is a model. [`moonlet compare`](comparing.md) can, if there is a right version to compare with and the backend can run both.

## Following a PyTorch program

[`moonlet follow`](pytorch.md) compares the logs of a run with an IR file.

- **It does not know every operation** ([what it knows](../crates/compiler/follow/README.md)). If it meets another one, it tries to compute small tensors with random inputs, and says `different` or `looks equal`. It cannot compute every operation of PyTorch: with the others the answer is `unclear`, also for a right program.
- **It refuses systems** with sizes that are known only later, with several programs, or with other communication than `all_reduce`, `switch_reduce`, `all_gather` and `send` of whole values.
- **It does not understand `reduce_scatter` and `all_to_all`** in a run. The answer is then `unclear`, also if the numbers are right. One change is understood: an `all_gather` and a sum for an `all_reduce`, or [the other way round](../crates/compiler/follow/README.md#an-exchange-of-another-kind).
- **It sees no wrong kernel,** because the log does not have the values that were computed.
- **PyTorch 2.14 to 2.16 only,** because the log uses parts of PyTorch that are not public. Backward passes and NCCL have not been tried. One real model has: SmolLM2-135M on three processes of a CPU.

## Running

- **One computer, on the CPU.** There is no supported backend for other hardware, and executables are for the CPU too.
- **A GPU only as an example.** [`examples/cuda`](../examples/cuda/src/lib.rs) is a device program for `moonlet run` that computes on an NVIDIA GPU.
  - It uses one GPU, the first, also for several devices: two have shared it. Several GPUs have not been tried.
  - It starts [kernels that were compiled before](../examples/cuda/kernels/README.md), for one generation of GPUs. They are not in the repository; a script makes them.
  - There are kernels for all standard instructions, but not for all element types: `convert` goes only from `i32`, `bf16` and `f16` to `f32`, and from `f32` to `bf16` and `f16`. A program with an instruction without a kernel is refused before it starts.
  - The tests on GitHub have no GPU, so they do not check it.
- **What can run**: all compute instructions, but no `rename` with a range condition, and `all_reduce`, `all_gather`, `send` and `move`.
- **Only small programs have been run**, such as products, attention, pipelines and a normalisation, on up to 18 devices, and one small model: SmolLM2-135M with its weights, 12 tokens on three devices. Its results differ from those of PyTorch by at most 1.3e-4, where the largest is 28. No large model has been run.
- **A very small Qwen4 with random weights has been run too:** the text part of `transformers` 5.27.1 with 4 layers and 26,372 weights, on one and on two devices. Its 31 exchanges are those of the library's plan, in the same order and with the same bytes. The numbers agree within 7e-7, where the largest is 1.6, but only if both sides choose in the same way between equal scores in a `topk`. PyTorch promises no choice there, and the unchanged code gave the same numbers for 3 of 8 inputs. The run in PyTorch has not been compared with `moonlet follow`.
- **Computed in `f64`, stored in the element type.** `bf16`, `f16`, `f32`, `f64`, `i32` and `i64` can be run and built: each result is rounded once to its [element type](../SPEC.md#38-element-types). So the last digits are not those of hardware that computes in `bf16` itself, and it is not faster. An input without an element type in the model is `f32`.
- **The CPU backend is not optimised.** The loops are plain, a collective goes through one device, and work does not overlap. For two devices that multiply 1024 × 1024 matrices, five runs of each took 227–253 ms interpreted and 220–239 ms built. This is a rough figure, with process start and files included, from a computer that was busy with other work.
- **A device that hangs without ending is not noticed.** The others wait for it, as they would for a long computation.
- **The CPU backend only imitates memories.** It keeps all values in ordinary memory: they are right, but sizes are not enforced and times are not real. A device of your own gets the sizes, and [keeps to them](extending.md#a-backend-with-memory-of-its-own). `moonlet-cost` refuses programs with values in other memories than the default one.

## Times

- **Measured times are those of one CPU,** with processes instead of chips and loopback instead of links. Executables and other device programs are not timed yet.
- **Estimated times have been compared with measurements only on one CPU** ([what came out](../crates/compiler/cost/README.md#compared-with-measured-times)). `moonlet-cost` does not read files with named programs.
