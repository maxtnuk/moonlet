# The random programs

How the programs were made that say [how often `plan.follow` is right](mistakes.md), and which of them it had seen before.

- **Small layers with random numbers:** MLPs, attention, a block with both, and a table, in `f32` and `bf16`. On two ranks also experts, `f16` and `autocast`.
- **We chose the kinds of mistakes,** such as a missing `all_reduce`, pieces in the wrong order or a wrong mask. Yours can be of another kind: the [reported bugs](mistakes.md#reported-bugs) are the better measure, but they are few.
- **One computer,** with two RTX PRO 6000 Blackwell and PyTorch 2.16.
- **Left out of the tables:** programs in 16 bits where rounding is as large as the mistake could be. These are 137 on two ranks, and 19 on four.

## Unusual programs

6,757 of the 20,000 programs on two ranks combine a layer, a type, a mistake and ways to communicate as no program did with which the rules were corrected. Of the right ones among them, only 25 % were `matches`:

| Numbers | `matches` | `looks equal` | `unclear` | `different` |
|---|---|---|---|---|
| wrong: 5,713 | **0** | **0** | 860 | 4,853 |
| right: 919 | 231 | 0 | 630 | 58 |

## What the rules had seen

**On two ranks,** the rules of `follow` had been corrected with 30,000 other programs from the same generator:

- Before the corrections, 711 right ones of these were `different`.
- None of the 16,050 wrong ones is called right.
- A later change, for four ranks, changed none of the answers on two ranks.

**On four ranks,** there were 908 false alarms before `follow` learned [other steps than in the plan](../pytorch/other-exchanges.md#other-steps-than-in-the-plan). Now there are 48. These rules were written after seeing the programs, so new ones can do worse. One of the rules made 29 wrong programs `unclear`.
