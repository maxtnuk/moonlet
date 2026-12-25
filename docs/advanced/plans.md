# More about plans

To run a plan, or to see it in a browser, [Read a plan](../plan.md) is enough. Read these pages if you want to understand every line of one, or write one by hand.

| You want to know | Read |
|---|---|
| what each part of a line means | [The text of a plan](../files/plan.md) |
| why there is an `all_reduce` | [Find out why a line communicates](../plan/why.md) |
| what one device does, step by step | [See what each device does](../plan/devices.md) |
| what each kind of communication does, on a small plan | [Kinds of communication](../plan/communication.md) |
| whether it fits into the memory | [Devices with several memories](../plan/memory.md) |
| how a value is computed in several rounds | [Loops over pieces](../plan/loops.md) |
| whether a file is right | [`moonlet check`](../commands/check.md) |

## All marks

[The text of a plan](../files/plan.md#the-state-of-a-value) explains the first ones. A type can have:

| Mark | Meaning |
|---|---|
| `hidden:4/chip` | divided over the chips |
| `hidden:4/(node·chip)` | divided over both levels. The first one counts most: node 0 has the first half |
| `ffn:16▹18/chip` | 16 entries, [padded](../placements/uneven.md) with zeros to 18, so that 3 chips can divide them |
| `tok:..4096` | at most 4096. The size is [found in the inputs](../python.md#a-size-that-is-left-open) when the program starts |
| `tok:..4096▹×8` | the same, padded with zeros to a multiple of 8 |
| `+chip` | a part of a sum over the chips |
| `^` | whole, on every device |
| `^chip` | whole, on every chip of a node |
| `@node:0` | only there in node 0 |

A value can have a mark for each level: `{tok:8/node, ffn:16} f64 +chip` is divided over the nodes, and within a node it is a part of a sum. A state follows from the instruction and what it reads. `silu` of a part of a sum is refused: `silu(a) + silu(b)` is not `silu(a + b)`, so the parts must be added up before.

[SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state) has the state that every instruction gives, and what it computes. The exact rules are in the [specification](../../SPEC.md).
