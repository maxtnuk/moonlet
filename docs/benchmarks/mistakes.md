# Does it find mistakes?

[`plan.follow`](../pytorch.md) was asked about random programs, and about bugs that were reported for other projects. With `inputs=`, it called no wrong program right. But it does not know the answer for many right ones, and calls some of them `different`.

## Random programs on two ranks

20,000 programs ran on two GPUs with NCCL. Their numbers say whether they are right.

| Numbers | `matches` | `looks equal` | `unclear` | `different` |
|---|---|---|---|---|
| wrong: 10,607 | **0** | **0** | 1,067 | 9,540 |
| right: 9,256 | 6,318 | 80 | 2,679 | 179 |

- **No false alarm:** of the 9,059 programs without a mistake, none was `different`. The 179 have a mistake that did not change the numbers this time, such as a result that is read before `wait()`.
- **Give `inputs=`.** Without it, 673 wrong programs were `matches` or `looks equal`: they had wrong cells in an input, and said the right place.
- **Not in the table:** 137 programs in 16 bits, where rounding is as large as the mistake could be.

The rules of `follow` had been corrected with 30,000 others from the same generator. A later change, for four ranks, changed none of these answers. None of the 16,050 wrong ones there is called right either. Before the corrections, 711 right ones were `different`.

**Unusual programs are harder.** 6,757 of the 20,000 combine a layer, a type, a mistake and ways to communicate as none of the 30,000 did. Of the right ones among them, only 25 % were `matches`:

| Numbers | `matches` | `looks equal` | `unclear` | `different` |
|---|---|---|---|---|
| wrong: 5,713 | **0** | **0** | 860 | 4,853 |
| right: 919 | 231 | 0 | 630 | 58 |

## Random programs on four ranks

20,000 others ran on the same two GPUs, with two ranks on each. The plans divide an axis over chips, over nodes, or over both.

| Numbers | `matches` | `looks equal` | `unclear` | `different` |
|---|---|---|---|---|
| wrong: 11,801 | **0** | **0** | 977 | 10,824 |
| right: 8,180 | 3,546 | 453 | 3,514 | 667 |

**Here are false alarms:** 466 of the 7,937 programs without a mistake were `different`. Most of them do one of the steps over two levels with another kind of exchange, such as a `reduce_scatter`, or messages. There were 908 before `follow` learned [other steps than in the plan](../pytorch/exchanges.md#other-steps-than-in-the-plan). That rule was written after seeing these programs, so new ones can do worse.

Without `inputs=`, 316 wrong ones were `matches` or `looks equal`. 19 programs in 16 bits are not in the table.

## Reported bugs

These are small copies of reported bugs, and not the original code. Each has a wrong program and a fixed one. Nobody had looked at 19 of the bugs while the rules were written. The other 16 were used to improve them, so their last column says little about a new bug.

| | 19 new bugs, first answer | 16 others, first answer | the same 16 now |
|---|---|---|---|
| the wrong program is `different` | 12 | 9 | 15 |
| the fixed program is `different`: a false alarm | 6 | 0 | 0 |
| only the wrong program is `different` | 7 | 9 | 15 |
| and the fixed one `matches` or `looks equal` | 1 | 7 | 14 |

No wrong program was called right: the others were `unclear`. A 20th new bug could not be asked about, because no placement says how it divides its inputs.

## What becomes unclear

- **Another way to communicate** than in the plan: `dist.reduce`, a `broadcast`, or `send` and `recv` for a collective. About 70 % of the `unclear` right programs on two ranks have one of these.
- **Attention and norms in 16 bits.** Attention is known in `f32` and `f64` only.
- **In the reported bugs:** the choice of experts in a mixture of experts, and a loss.

[Reasons for an unclear answer](../pytorch/unclear.md) has more.

## How they were made

- **Small layers with random numbers:** MLPs, attention, a block with both, and a table, in `f32` and `bf16`. On two ranks also experts, `f16` and `autocast`.
- **We chose the kinds of mistakes,** such as a missing `all_reduce`, pieces in the wrong order or a wrong mask. Yours can be of another kind: the reported bugs are the better measure, but they are few.
- **One computer,** with two RTX PRO 6000 Blackwell and PyTorch 2.16. The reported bugs ran on a CPU; 35 of the 38 programs of the new ones also ran with NCCL, with the same kinds of answers. Not tried: four GPUs, several computers and whole models.
