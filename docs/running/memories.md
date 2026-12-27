# Memories and loops on the CPU

> **Provisional:** memories and loops in a plan [may change or go away](../../SPEC-PROVISIONAL.md#5-memory).

A value can be in [another memory](../plan/memory.md) than the default one, as `x.s : {tok:64, h:512/core} f32 in scratch`. The CPU has no such memory. `moonlet run`, `build` and `same` put the value into ordinary memory and say so once, on the standard error:

```text,wrap
note: ordinary memory stands for scratch: the values are right, but sizes are not enforced and times are not real
```

To run with memories that are real, [write a device with several memories](../../crates/runtime/runtime/README.md#write-a-device-with-several-memories). How a plan names them, and how to see whether they are large enough, is in [Devices with several memories](../plan/memory.md).

## Loops over pieces and tokens

A loop that [goes through a value piece by piece](../plan/loops.md), or that `moonlet compile --loops` makes from a [`repeat` with a value for each token](../placements/loops.md#over-tokens), is one line of a device program, with its lines below it. The device does them once for every round:

- **A piece** that a line reads, `x[tok/i]`, is not copied, unless it goes into another memory. What the rounds put together has one place from the start, and the line that makes a piece writes it there if it can.
- **A sum** `+i` is rounded after every round, so its last digits can differ from those of the same sum without a loop.
- **What a round makes for itself** is freed when nobody in the round reads it any more, so a small memory is free again for the next round.

`moonlet run --times` measures such a loop as one line. `moonlet build` refuses it so far. For such a `repeat`, compile without `--loops` to build it.
