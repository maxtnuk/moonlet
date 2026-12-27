# Estimates on one GPU

The estimates of the [model `basic`](../cost.md#the-constants) were compared with real times on an RTX 4060 Ti with the operations of PyTorch. There are pages for [one CPU](one-cpu.md) and for [two real GPUs](estimates.md) too.

- **MLP layers:** 9 of 10 plans were within 15 %, and one was estimated 27 % too long.
- **Attention:** up to 27 % too short.
- **Single operations longer than 0.2 ms,** in `f32` and `bf16`: all 57 were within 25 %, and half within 4 %.
- **Not counted:** the order of the axes, caches, and a program that is too slow for its device.

## One GPU

[`rtx-4060-ti.constants`](../../crates/compiler/cost/rtx-4060-ti.constants) has the speeds of this GPU, as [`Hardware.measure()`](../cost/estimate.md#measure-a-gpu) gave them. Only the latency of the link was measured by hand. None was fitted to the plans below.

**A whole plan.** These are the two layers of [Compute in pieces](../placements/in-pieces.md), with computing and communicating at the same time. The GPU did the lines of one device in their order, and had all of them before it began. **There was no second device:** for every `all_reduce`, as many bytes as it would exchange went over PCIe in both directions.

| pieces of `tok` | measured | estimated | |
|---|---|---|---|
| 1 | 2.39 ms | 2.32 ms | −3 % |
| 2 | **1.95 ms** | 1.90 ms | −2 % |
| 4 | 1.97 ms | **1.87 ms** | −5 % |
| 8 | 2.23 ms | 1.90 ms | −15 % |
| 16 | 3.09 ms | 2.94 ms | −5 % |
| 32 | 5.15 ms | 5.34 ms | +4 % |

Two and four pieces took nearly the same time. Four hid 86 % of the communication, and the estimate says 90 %.

## Other plans

| | measured | estimated | |
|---|---|---|---|
| attention, one device | 4.84 ms | 3.51 ms | −27 % |
| attention, `chip: head` | 3.01 ms | 2.24 ms | −26 % |
| attention in `bf16`, one device | 2.16 ms | 1.63 ms | −24 % |
| attention in `bf16`, `chip: head` | 1.31 ms | 1.06 ms | −19 % |
| the two layers in `bf16`, 1 piece | 0.91 ms | 0.86 ms | −6 % |
| 2 pieces | 0.70 ms | 0.65 ms | −6 % |
| 4 pieces | **0.68 ms** | **0.65 ms** | −4 % |
| 8 pieces | 0.77 ms | 0.97 ms | +27 % |

## What the estimate leaves out

- **The order of the axes** is not in the facts. In the attention, `softmax` got its values in one that PyTorch copies first, and took twice as long as estimated.
- **What fits into the cache** of the GPU is 2 to 6 times faster than estimated, as the weights of the 8 pieces in `bf16`.
- **To begin an operation** takes the GPU 1.4 to 2.7 µs. This is `start`. But Python needs 3 to 9 µs to give it one, and the GPU waits if the operations are shorter: 32 pieces then took 7 to 28 ms instead of 5.
- **To begin a communication** took 6 to 20 µs, and not the latency of one copy. It is not in the constants, because these copies are no real link.
- **`bf16` multiplies four times as fast** as `f32`, 2.2e13 per second.
