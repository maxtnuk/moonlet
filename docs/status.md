# Status

Moonlet is experimental and under active development. The Python names and the format of the files can change in any release. The [changelog](../CHANGELOG.md) says what did, and what may change most.

What does not work yet is under [Limits](limits.md). This page says what has been tried.

## Running plans

- **Small programs** such as products, attention, pipelines and a normalisation, on up to 18 devices of one CPU.
- **One small model:** SmolLM2-135M with its weights, 12 tokens on three devices. Its results differ from those of PyTorch by at most 1.3e-4, where the largest is 28.
- **A very small Qwen4 with random weights:** the text part of `transformers` 5.27.1 with 4 layers and 26,372 weights, on one and on two devices. Its 31 exchanges are those of the library's plan, in the same order and with the same bytes. The numbers agree within 7e-7, where the largest is 1.6, but only if both sides choose in the same way between equal scores in a `topk`. PyTorch promises no choice there, and the unchanged code gave the same numbers for 3 of 8 inputs. The run in PyTorch has not been compared with `moonlet follow`.
- **No large model has been run.** The [Llama 3 8B example](../crates/frontend/logical/examples/llama3-8b.logical.moonlet), with small sizes, is only compiled: on two chips, to 1367 instructions, or to 66 with `--loops`.
- **A GPU** only with [`examples/cuda`](../examples/cuda/src/lib.rs). The tests on GitHub have no GPU, so they do not check it.

## Checking PyTorch programs

- **Versions:** PyTorch 2.14 to 2.16.
- **`gloo` and NCCL,** NCCL on two GPUs of one computer. Several computers have not been tried.
- **Random programs and reported bugs:** [how often the answer was right](benchmarks/mistakes.md).
- **One real model:** SmolLM2-135M on three processes of a CPU.
- **Code that a library divides,** only in small tests: with `DTensor`, and [two layers of LitGPT](examples/bias-in-litgpt.md).

## Estimated times

They have been compared with measurements on [two GPUs of one computer](benchmarks/estimates.md), on [one GPU](benchmarks/one-device.md) and on [one CPU](benchmarks/one-cpu.md). These were single layers and small programs: never a whole model, more devices, or several computers.
