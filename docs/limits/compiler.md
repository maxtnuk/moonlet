# Limits of placements and the compiler

What a placement and a plan cannot say yet, and what `compile` and the commands for plans do not do.

## The compiler

- **It gathers in the middle of a program by a fixed rule**, and says so with the bytes ([the rule](../placements/gathering.md)). It does not ask which choice is faster. For single values, [the placement can say something else](../placements/again.md).
- **Every group of a level must have the same number of devices.**
- **It does not say how to go round a ring.** A level is joined through a switch, or, with `ring`, `line` or `full` at the end of its line, only between neighbours or each with each ([SPEC 1.2](../../SPEC.md#12-the-system-file)). A grid is a level for each direction. The plan says which devices take part, not in which order they pass the data on; that is up to whatever runs it. [Faster links](../placements/communication.md#in-which-order) that join equal parts of a level are used first.
- **Some links have no form of their own,** such as a twisted torus. They can be written with `edge` lines that replace those of the level, but only with another name: then `moonlet compile` stops where the devices must communicate.
- **Loops are only written with `--loops`**, which Python does not have yet. [Which ones, and which tools take them](../placements/loops.md). A loop that also copies every piece into another memory [is written by hand](../plan/loops.md).
- **It leaves every value in the default memory** and writes no `copy`. If the topology says that an instruction is computed only in another one, it stops.

## The verifier

`moonlet check` does not notice `mul` where `add` was meant, because the types are the same ([SPEC 4](../../SPEC.md#4-what-can-be-judged-and-by-what)). [`moonlet same`](../comparing.md) can, if there is a model, or if there is a right version to compare with and the backend can run both.

## `moonlet split`

It refuses a plan that breaks a rule or is outside the core form ([SPEC 1.1](../../SPEC.md#11-the-symbols-and-instructions-of-a-line)), levels whose groups differ in size, stages over only a part of a level, and an instruction of your own ([SPEC 1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)) that gathers over several digits in an order other than that of the `split` line and has no `order=`. So do `run` and `build`, which split a plan first.

## The format

- **Provisional first steps** are the line `split chip = chip.a:4 × chip.b:2`, which uses one level as several digits ([SPEC 1.3](../../SPEC.md#13-one-level-used-as-several-digits-provisional)), several programs in one file ([1.4](../../SPEC.md#14-several-programs-in-one-file-provisional)), `op` lines ([1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)), loops ([1.7](../../SPEC.md#17-loops-provisional)), the memory of a device ([3.10](../../SPEC.md#310-memory-provisional)), and the files of `moonlet split` ([`moonlet split`](../commands/split.md#the-folder)).
- **Several programs in one file:** so far a value can only be moved from a program that runs on a single device. SPEC [1.4](../../SPEC.md#14-several-programs-in-one-file-provisional) and [3.7](../../SPEC.md#37-rules-for-several-programs-provisional) list what is refused.
- **9 questions are open** ([SPEC 6](../../SPEC.md#6-open-questions)).
- **The instruction set** covers what was needed for transformer inference: [compute instructions](../../SPEC.md#33-compute-instructions-input-state--output-state), [communication](../../SPEC.md#34-communication-instructions), `move` between programs, and `loop`. More [can be added](../extending/instruction.md), but the `moonlet` command reads only those that an `op` line can define.
