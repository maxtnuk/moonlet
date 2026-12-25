# Benchmarks

What was measured, and what came out. Each page also says how, and what was not tried.

| Question | Result | Page |
|---|---|---|
| Does `follow` find mistakes? | it called none of 10,607 random programs with wrong numbers right, if it got the inputs, and none of 9,059 without a mistake `different` | [Does it find mistakes?](benchmarks/mistakes.md) |
| And bugs of real projects that it had not seen? | copies of 19: it told 7 from the fixed program. It called 6 of the fixed ones `different`, and no wrong one right | [Does it find mistakes?](benchmarks/mistakes.md) |
| Does the estimate choose the right placement? | in 419 of 433 cases, on two GPUs | [Estimates and two real GPUs](benchmarks/estimates.md) |
| Does it help to compute and communicate at the same time? | up to 37 % sooner | [Communication between two GPUs](benchmarks/communication.md) |
| Which sizes should a placement avoid? | odd ones: twice as slow in `bf16` | [Shapes that are slow on a GPU](benchmarks/slow-shapes.md) |
| How much does it cost to record a run? | 2 to 4 ms for each small layer, less for large ones | [What recording a run costs](pytorch/record.md#what-it-costs) |
| How good are the estimates on one device? | 9 of 10 MLP plans within 15 % on a GPU | [Estimates on one GPU and one CPU](benchmarks/one-device.md) |

- **All of it is small.** These are single layers with random numbers, on one or two GPUs of one computer. Whole models and several computers have not been tried.
- **The GPUs** are two RTX PRO 6000 Blackwell on PCIe 5, with PyTorch 2.16 and NCCL, in December 2026. [Estimates on one GPU and one CPU](benchmarks/one-device.md) are from an RTX 4060 Ti and a desktop computer.
- **Your numbers will differ.** [`Hardware.measure`](python/estimate.md#measure-a-gpu) and [`Link.measure`](python/link.md) take those of your own computer.
