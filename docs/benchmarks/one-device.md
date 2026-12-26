# Estimates on one GPU and one CPU

The estimates of the [model `basic`](../cost.md#the-constants) were compared with real times on one GPU and one CPU, with constants measured on each. For several devices, see [two real GPUs](estimates.md).

- **On the GPU:** 9 of 10 plans of MLP layers were within 15 %, and an attention layer was up to 27 % too short.
- **Not counted:** the order of the axes, caches, and a program that is too slow for its device.

## One GPU

An RTX 4060 Ti with the operations of PyTorch. [`rtx-4060-ti.constants`](../../crates/compiler/cost/rtx-4060-ti.constants) has its speeds, as [`Hardware.measure()`](../python/estimate.md#measure-a-gpu) gave them. Only the latency of the link was measured by hand. None was fitted to the plans below.

**A whole plan.** These are the two layers of [Compute in pieces](../placements/in-pieces.md), with computing and communicating at the same time. The GPU did the lines of one chip in their order, and had all of them before it began. **There was no second chip:** for every `all_reduce`, as many bytes as it would exchange went over PCIe in both directions.

| pieces of `tok` | measured | estimated | |
|---|---|---|---|
| 1 | 2.39 ms | 2.32 ms | −3 % |
| 2 | **1.95 ms** | 1.90 ms | −2 % |
| 4 | 1.97 ms | **1.87 ms** | −5 % |
| 8 | 2.23 ms | 1.90 ms | −15 % |
| 16 | 3.09 ms | 2.94 ms | −5 % |
| 32 | 5.15 ms | 5.34 ms | +4 % |

Two and four pieces took nearly the same time. Four hid 86 % of the communication, and the estimate says 90 %.

**Other plans:**

| | measured | estimated | |
|---|---|---|---|
| attention, one chip | 4.84 ms | 3.51 ms | −27 % |
| attention, `chip: head` | 3.01 ms | 2.24 ms | −26 % |
| attention in `bf16`, one chip | 2.16 ms | 1.63 ms | −24 % |
| attention in `bf16`, `chip: head` | 1.31 ms | 1.06 ms | −19 % |
| the two layers in `bf16`, 1 piece | 0.91 ms | 0.86 ms | −6 % |
| 2 pieces | 0.70 ms | 0.65 ms | −6 % |
| 4 pieces | **0.68 ms** | **0.65 ms** | −4 % |
| 8 pieces | 0.77 ms | 0.97 ms | +27 % |

- **The order of the axes** is not in the facts. In the attention, `softmax` got its values in one that PyTorch copies first, and took twice as long as estimated.
- **What fits into the cache** of the GPU is 2 to 6 times faster than estimated, as the weights of the 8 pieces in `bf16`.
- **To begin an operation** takes the GPU 1.4 to 2.7 µs. This is `start`. But Python needs 3 to 9 µs to give it one, and the GPU waits if the operations are shorter: 32 pieces then took 7 to 28 ms instead of 5.
- **To begin a communication** took 6 to 20 µs, and not the latency of one copy. It is not in the constants, because these copies are no real link.
- **Single operations longer than 0.2 ms,** in `f32` and `bf16`: all 57 were within 25 %, and half within 4 %.
- **`bf16` multiplies four times as fast** as `f32`, 2.2e13 per second.

## One CPU

`moonlet run --times` on a desktop computer and its loopback network: single instructions and products of two matrices. The smallest of many times counts.

**Which of two plans is faster?** Of 83 pairs of ways to split a product or a `softmax` that differed by more than 10 %, the estimated totals were right for 65, equal for 7 and wrong for 11. The plan with the lowest estimate took at most 1.5 times as long as the fastest one. Without `bytes_per_s.load` it was 63, 10 and 10, and 3.3 times.

- **Constants have to be measured.** With those of `example.constants` the compute times are up to 3000 times too short.
- **`softmax` and `silu` need a speed of their own.** They have no count of multiplications, and memory time alone was 11 and 4.5 times too short. With `bytes_per_s.softmax` and `bytes_per_s.silu` the estimates were within 2 % for `softmax` and 3 % for `silu` from 16384 cells on.
- **The shape of a `matmul` is not in the facts.** With 262144 multiplications each, 8×64×512 took 36 µs and 512×512×1 took 1396 µs.
- **`load` of a piece that is scattered** over the file is not in the facts either. If its parts are more than 4 KiB apart, each of them is read by itself.
- **Element types.** The CPU computes everything in `f64` and rounds, so `f32` was slower there, not twice as fast.
- **Small instructions** take 1 to 2 µs however small they are, which `start` can say now.
