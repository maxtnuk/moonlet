# Errors of an estimate

The estimates of `Basic` were compared with real times on one GPU and on one CPU, with constants measured on each of them. They were never compared with several real devices or a real network.

- **Large operations and a few pieces:** close, on the GPU mostly within 5 %.
- **Many small pieces:** too short. The constants below have no [`start`](../cost.md#the-constants), the time that it takes to begin an operation, and the time to begin a copy is longer than their latency.

## One GPU

An RTX 4060 Ti with the operations of PyTorch. [`rtx-4060-ti.constants`](../../crates/compiler/cost/rtx-4060-ti.constants) has its speeds, each from one large operation.

**A whole plan.** These are the two layers of [Compute in pieces](../placements/in-pieces.md), with computing and communicating at the same time. The GPU did the lines of one chip in their order. There was no second chip: for every `all_reduce`, as many bytes as it would exchange went over PCIe in both directions.

| pieces of `tok` | measured | estimated | |
|---|---|---|---|
| 1 | 2.30 ms | 2.33 ms | +1 % |
| 2 | 1.85 ms | 1.90 ms | +2 % |
| 4 | **1.84 ms** | 1.83 ms | 0 % |
| 8 | 2.10 ms | **1.80 ms** | −14 % |
| 16 | 3.33 ms | 2.68 ms | −20 % |
| 32 | 6.65 ms | 4.81 ms | −28 % |

Four pieces hide 90 % of the communication, and the estimate says 89 %. But it calls 8 pieces the fastest, and they take 14 % longer than 4.

**Single operations.** `matmul`, `add`, `mul`, `silu`, `softmax`, `rmsnorm` and copies of many sizes, in `f32` and `bf16`:

- **Longer than 0.2 ms:** all 55 that the constants are not from were within 25 %, and half of them within 2 %.
- **What fits into the cache** of the GPU is 2 to 6 times faster than estimated.
- **A small operation** takes about 3 µs however small it is, and a `matmul` 6 µs, if Python begins one at a time.
- **`bf16` multiplies four times as fast** as `f32`, 2.25e13 per second. The constants have one number, so measure it with the type of your model.

## One CPU

`moonlet run --times` on a desktop computer and its loopback network: single instructions and products of two matrices. Other programs were running, so the smallest of many times counts.

**Which of two plans is faster?** Of 83 pairs of ways to split a product or a `softmax` that differed by more than 10 %, the estimated totals were right for 65, equal for 7 and wrong for 11. The plan with the lowest estimate took at most 1.5 times as long as the fastest one. Without `bytes_per_s.load` it was 63, 10 and 10, and 3.3 times.

- **Constants have to be measured.** With those of `example.constants` the compute times are up to 3000 times too short.
- **`softmax` and `silu` need a speed of their own.** They have no count of multiplications, and memory time alone was 11 and 4.5 times too short. With `bytes_per_s.softmax` and `bytes_per_s.silu` the estimates were within 2 % for `softmax` and 3 % for `silu` from 16384 cells on.
- **The shape of a `matmul` is not in the facts.** With 262144 multiplications each, 8×64×512 took 36 µs and 512×512×1 took 1396 µs, because that CPU is fast along the last axis of the result.
- **`load` of a piece that is scattered** over the file is not in the facts either. If its parts are more than 4 KiB apart, each of them is read by itself.
- **Element types.** The CPU computes everything in `f64` and rounds, so `f32` was slower there, not twice as fast.
- **Small instructions** take 1 to 2 µs however small they are, which is not in the formula.
