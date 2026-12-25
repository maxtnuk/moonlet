# Communication between two GPUs

Two RTX PRO 6000 Blackwell in one computer, connected by PCIe 5, with NCCL. On paper, this link has 63 GB/s in each direction. These speeds were reached, with 256 MB on each GPU:

| | GB/s |
|---|---|
| `all_reduce` | 28 |
| `all_gather` | 25 |
| `send` | 26 |
| `send`, both ways at once | 20 |
| `all_to_all` | 38 |
| `reduce_scatter` | 50 |

Only half of the bytes leave the GPU for `all_to_all` and `reduce_scatter`.

**So measure your link.** [`Link.measure()`](../python/link.md) takes two seconds, and gave 26.8 GB/s here each time. With the number on paper and a latency of 1 µs, 24 divided layers were estimated 14 to 82 % too short.

## Communicate while computing

A GPU can compute the next [piece](../placements/in-pieces.md) while the last one is on its way. These are two MLP layers for 8,192 tokens in `bf16`, with the hidden axis of the MLP divided over the two GPUs:

![A line for the measured time, which falls from 10.60 ms in one piece to 7.12 ms in 8 pieces, and rises to 11.37 in 32. The estimated line stays near 7 ms from 8 pieces on.](pieces.svg)

| pieces | measured | estimated | |
|---|---|---|---|
| 1 | 10.60 ms | 11.67 ms | |
| 2 | 8.39 ms | 7.94 ms | 21 % sooner than in one piece |
| 4 | 7.96 ms | 7.30 ms | 25 % sooner |
| 8 | **7.12 ms** | 7.01 ms | 33 % sooner |
| 16 | 8.31 ms | 6.91 ms | 22 % sooner |
| 32 | 11.37 ms | 7.50 ms | 7 % later |

- **Pieces help large layers.** With the best number of pieces, 45 of 54 large divided layers became at least 10 % faster, and 110 of 218 in all. The best gain was 37 %.
- **Too many pieces cost time, and the estimate does not see it.** Up to 8 pieces it was close. For 32 it was much too short.
- **Many pieces of a small layer** were up to 2.6 times as fast as estimated: a message of up to 64 KiB began after about 13 µs, and not after the 33 of the estimate.

Not tried: more than two GPUs, several computers, and faster links such as NVLink.
