# What recording a run costs

[`Log`](../pytorch/record.md) writes down one call of a layer. The layer here is attention and an MLP with random numbers in `f32`, divided over two GPUs with NCCL. Each time is the middle one of several runs.

| tokens × hidden size | layers | without `Log` | with `Log` | with `cells=True` | files with `cells=True` |
|---|---|---|---|---|---|
| 128 × 512 | 1 | 0.5 ms | 4.6 ms | 14 ms | 9 MB |
| 512 × 1,024 | 1 | 0.6 ms | 4.1 ms | 41 ms | 36 MB |
| 512 × 1,024 | 8 | 4.1 ms | 25 ms | 0.36 s | 271 MB |
| 512 × 1,024 | 32 | 16 ms | 86 ms | 0.85 s | 1.1 GB |
| 2,048 × 2,048 | 1 | 4.2 ms | 5.3 ms | 0.25 s | 151 MB |
| 2,048 × 4,096 | 1 | 11 ms | 12 ms | 1.3 s | 570 MB |
| 2,048 × 4,096 | 4 | 44 ms | 45 ms | 4.8 s | 2.2 GB |

- **A log is small and soon written.** It adds 2 to 4 ms for each small layer, and 2 kB on each rank. If a layer is large, the GPU is still busy while Python writes, and less than 1 ms is added.
- **`cells=True` takes longer,** because it also writes the numbers of all inputs and weights. The files were in memory. On a disk it takes as long as the disk needs for them.
- **You pay once.** A log is one call, and a program that runs without `Log` is not touched.
