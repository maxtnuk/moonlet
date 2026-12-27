# Benchmarks

What was measured, and what came out. Each page also says how, and what was not tried.

## Does it find mistakes?

`plan.follow` was asked about PyTorch programs that were known to be right or wrong, with [`inputs=`](pytorch/weights.md):

| Programs | Wrong ones that it called right | False alarms: `different`, but without a mistake |
|---|---|---|
| random, on two ranks | **0** of 10,607 | **0** of 9,059 |
| random, on four ranks | **0** of 11,801 | **48** of 7,937 |
| bugs of real projects that it had not seen, as small copies | **0** of 19 | **6** of 19 |

- **Give `inputs=`.** Without it, 673 wrong programs on two ranks were called right, and 327 on four.
- **Often it does not know.** Then the answer is `unclear`: for 2,679 of the 9,256 programs with right numbers on two ranks, and 3,681 of 8,180 on four.
- **Of the 19 bugs,** it told 7 from the fixed program.

[All answers](benchmarks/mistakes.md), and [how the random programs were made](benchmarks/random-programs.md).

## How long does it take?

| Question | Result | Page |
|---|---|---|
| Does the estimate choose the right placement? | in 419 of 433 cases, on two GPUs | [Estimates and two real GPUs](benchmarks/estimates.md) |
| How good are the estimates on one device? | on a GPU, 9 of 10 MLP plans within 15 %, and attention up to 27 % too short | [One GPU](benchmarks/one-device.md), [one CPU](benchmarks/one-cpu.md) |
| Does it help to compute and communicate at the same time? | up to 37 % sooner | [Communication between two GPUs](benchmarks/communication.md) |
| Which sizes should a placement avoid? | odd ones: twice as slow in `bf16` | [Shapes that are slow on a GPU](benchmarks/slow-shapes.md) |
| How much does it cost to record a run? | 2 to 4 ms for each small layer, less for large ones | [What recording a run costs](pytorch/record.md#what-it-costs) |

## What is not in these numbers

**All numbers above are of small programs:** a few layers with random numbers, or small copies of bugs, on one computer. Whole models were only tried one by one:

| | Tried | Not yet |
|---|---|---|
| Are the results of a plan right? | SmolLM2-135M with its weights, and a very small Qwen4 with random ones: [how close they were](status.md#running-plans) | a large model |
| `plan.follow` | SmolLM2-135M on [three processes of a CPU](status.md#checking-pytorch-programs) | a large model, four GPUs, several computers |
| Estimated times | layers only | a whole model, more than two GPUs, several computers |

- **The GPUs** are two RTX PRO 6000 Blackwell on PCIe 5, with PyTorch 2.16 and NCCL, in December 2026. The estimates on one device are from an RTX 4060 Ti and a desktop computer.
- **Your numbers will differ.** [`Hardware.measure`](cost/estimate.md#measure-a-gpu) and [`Link.measure`](cost/link.md) take those of your own computer.
