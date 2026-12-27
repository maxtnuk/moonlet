# Does it find mistakes?

[`plan.follow`](../pytorch.md) was asked about random programs, and about bugs that were reported for other projects.

- **With `inputs=`, it called no wrong program right.** Without, it did.
- **It does not know the answer for many right programs.** Then it says `unclear`.
- **It calls some right programs `different`:** 48 of 7,937 on four ranks, and 6 of the 19 fixed programs for new bugs. On two ranks it was none.

## Random programs on two ranks

20,000 programs ran on two GPUs with NCCL. Their numbers say whether they are right.

| Numbers | `matches` | `looks equal` | `unclear` | `different` |
|---|---|---|---|---|
| wrong: 10,607 | **0** | **0** | 1,067 | 9,540 |
| right: 9,256 | 6,318 | 80 | 2,679 | 179 |

- **No false alarm:** of the 9,059 programs without a mistake, none was `different`. The 179 have a mistake that did not change the numbers this time, such as a result that is read before `wait()`.
- **Give `inputs=`.** Without it, 673 wrong programs were `matches` or `looks equal`: they had wrong cells in an input, and said the right place.
- **Unusual programs are harder.** Of the right ones among them, [only 25 % were `matches`](random-programs.md#unusual-programs).

## Random programs on four ranks

20,000 others ran on the same two GPUs, with two ranks on each. The plans divide an axis over the devices of a node, over the nodes, or over both.

| Numbers | `matches` | `looks equal` | `unclear` | `different` |
|---|---|---|---|---|
| wrong: 11,801 | **0** | **0** | 1,012 | 10,789 |
| right: 8,180 | 3,754 | 496 | 3,681 | 249 |

- **48 false alarms** among 7,937 programs without a mistake. Most add up equal copies and divide.
- **New programs can do worse.** Some rules of `follow` were [written after seeing these](random-programs.md#what-the-rules-had-seen).
- **Without `inputs=`,** 327 wrong ones were `matches` or `looks equal`.

## Reported bugs

These are small copies, and not the original code. Each has a wrong program and a fixed one. Nobody had looked at 19 of the bugs while the rules were written. The other 16 were used to improve them, so their last column says little about new ones.

| | 19 new bugs, first answer | 16 others, first answer | the same 16 now |
|---|---|---|---|
| the wrong program is `different` | 12 | 9 | 15 |
| the fixed program is `different`: a false alarm | 6 | 0 | 0 |
| only the wrong program is `different` | 7 | 9 | 15 |
| and the fixed one `matches` or `looks equal` | 1 | 7 | 14 |

No wrong program was called right: the others were `unclear`. A 20th new bug could not be asked about, because no placement says how it divides its inputs.

These programs ran on a CPU. 35 of the 38 programs of the new ones also ran with NCCL, with the same kinds of answers.

## What becomes unclear

- **Another way to communicate** than in the plan: `dist.reduce`, a `broadcast`, or `send` and `recv` for a collective. About 70 % of the `unclear` right programs on two ranks have one of these.
- **Attention and norms in 16 bits.** Attention is known in `f32` and `f64` only.
- **In the reported bugs:** the choice of experts in a mixture of experts, and a loss.

[More reasons](../pytorch/unclear.md). Not in these numbers: four GPUs, several computers, and whole models, of which [one was tried](../status.md#checking-pytorch-programs).
