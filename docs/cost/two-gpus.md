# Estimates and two real GPUs

2,534 plans were estimated, and then run on two GPUs with PyTorch and NCCL.

- **Which placement is the fastest?** The estimate was right, or lost less than 5 %, in 345 of 359 cases.
- **How long does it take?** 80 % of the plans took between 0.9 and 1.5 times as long as estimated.

The plans are forward passes of one or two layers with random numbers: MLPs, attention, and a block with both, in `f32`, `bf16` and `f16`. The two GPUs, RTX PRO 6000 Blackwell, are in one computer and connected by PCIe 5. [`Hardware.measure`](../python/estimate.md#measure-a-gpu) gave the speeds of the GPUs, and a `send` of 256 MB that of the link.

## One line after the other

| | plans | middle error | 80 % of the plans |
|---|---|---|---|
| eight sizes, all powers of two | 672 | +2 % | −20 % to +15 % |
| random sizes | 1,098 | −10 % | −32 % to +11 % |
| random sizes, up to 350 ms | 554 | +1 % | −30 % to +12 % |
| [divided again](../placements/again.md) in the middle | 210 | −16 % | −70 % to +12 % |

−10 % means that the estimate is too short. A second run of the first 672 plans gave the same times: half of them within 0.2 %.

**The order counts more than the time.** If two placements differed by more than 10 %, the estimate had them in the right order in 1,594 of 1,629 pairs. Of the large layers, it found the fastest placement in all 89 cases. Its worst choice took 0.24 ms instead of 0.04: a small layer with 128 tokens.

## Measure the link

The estimate is only as good as the numbers of the link. On paper, PCIe 5 has 63 GB/s. With that and a latency of 1 µs, 24 divided layers were estimated 14 to 82 % too short. NCCL reached this, with 256 MB on each GPU:

| | GB/s |
|---|---|
| `all_reduce` | 28 |
| `all_gather` | 25 |
| `send` | 26 |
| `send`, both ways at once | 20 |
| `all_to_all` | 38 |
| `reduce_scatter` | 50 |

Only half of the bytes leave the GPU for `all_to_all` and `reduce_scatter`. All estimates on this page use `bw=25.9` and a latency of 33 µs.

## In pieces

Two layers for 8,192 tokens in `bf16`, with `chip: ffn` and [in pieces](../placements/in-pieces.md), while computing and communicating overlap:

| pieces | measured | |
|---|---|---|
| 1 | 10.60 ms | |
| 2 | 8.39 ms | 21 % sooner |
| 4 | 7.96 ms | 25 % sooner |
| 8 | **7.12 ms** | 33 % sooner |
| 16 | 8.31 ms | 22 % sooner |
| 32 | 11.37 ms | 7 % later |

For 8 pieces, the estimate was 7.01 ms. For 32 it was 7.50, much too short. With the best number of pieces, 110 of 218 divided plans became at least 10 % faster, and so did 45 of the 54 large ones. The best gain was 37 %.

## Odd sizes are slow

In `bf16` and `f16`, a `matmul` took about twice as long if the axis that it sums over, or the columns of its result, had an odd size on the device. This is not in the estimates.

| columns, `bf16` | 4,088 | 4,093 | 4,094 | 4,096 |
|---|---|---|---|---|
| 2,048 × 4,096 times 4,096 × columns | 0.20 ms | **0.41 ms** | 0.21 ms | 0.19 ms |

Multiples of 8 are the best. 4,096 columns of which 3 are cut off took 0.19 ms too. The rows, and `f32`, made no such difference. So look at the sizes that a placement leaves: 8,186 columns are even, and half of them are 4,093.

## What was estimated badly

- **A `softmax` along an axis that is not the last one in memory.** PyTorch does its cells one after the other, 0.4 µs for each. For 4,096 × 4,096 cells in `f32` this took 1.69 ms, and 0.08 along the last axis. The estimate was the same for both, and [`step.softmax`](../cost.md) counts it now. With a copy that makes the axis the last one, and a copy back, it took 0.16 ms.
- **The `softmax` of attention,** also along the last axis, took twice as long as estimated: PyTorch first copies what a product of several heads gave. This is most of what is missing in the times of attention, 19 % in the middle.
- **Many pieces of a small layer** were up to 2.6 times as fast as estimated. A message of up to 64 KiB began after about 13 µs, and not after 33.

Not tried: more than two GPUs, several computers, faster links such as NVLink.
