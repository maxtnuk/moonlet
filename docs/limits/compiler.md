# Limits of placements and the compiler

What a placement and a plan cannot say yet, and what `compile` and the commands for plans do not do.

## The compiler

- **It gathers in the middle of a program by a fixed rule**, and says so with the bytes ([the rule](../placements/gathering.md)). It does not ask which choice is faster. For single values, [the placement can say something else](../placements/again.md).
- **Every group of a level must have the same number of devices.**
- **It does not say how to go round a ring.** A level is joined through a switch, or, with `ring`, `line` or `full` at the end of its line, only between neighbours or each with each ([SPEC 1.2](../spec.md#12-the-system-file)). A grid is a level for each direction. The plan says which devices take part, not in which order they pass the data on; that is up to whatever runs it. [Faster links](../placements/communication.md#in-which-order) that join equal parts of a level are used first.
- **Some links have no form of their own,** such as a twisted torus. They can be written with `edge` lines that replace those of the level, but only with another name: then `moonlet compile` stops where the devices must communicate.
- **Loops are only written with `--loops`**, which Python does not have yet. [Which ones, and which tools take them](../placements/loops.md). A loop that also copies every piece into another memory [is written by hand](../plan/loops.md).
- **It leaves every value in the default memory** and writes no `copy`. If the topology says that an instruction is computed only in another one, it stops.

## The verifier

`moonlet check` sees only the plan, not the model or the placement it was made from. So it accepts a plan that keeps all rules, and does something else than you meant:

- **`mul` where `add` was meant,** because the types are the same ([SPEC 4](../spec.md#4-what-can-be-judged-and-by-what)). [`moonlet same`](../comparing.md) can find this, if there is a model, or if there is a right version to compare with and the backend can run both.
- **A result that is never gathered.** If the last `all_gather` is missing and the plan returns `y.s : {tok:8, ffn:16/chip}`, every device returns its piece. That is a plan too.
- **An input that every device loads whole,** although the placement divides it. If a device then reads only its piece, there is a note (`LD3`), and the exit code is 0. Whether it is a mistake [depends on the placement](../spec/provisional.md#6-open-questions).

`compile` writes the `all_gather` and loads the pieces by itself. So look for the last two in plans that were written or changed by hand.

## `moonlet split`

It refuses a plan that breaks a rule or is outside the core form ([SPEC 1.1](../spec.md#11-the-symbols-and-instructions-of-a-line)), levels whose groups differ in size, stages over only a part of a level, and an instruction of your own ([SPEC-PROVISIONAL 3](../spec/provisional.md#3-instructions-that-a-file-defines)) that gathers over several digits in an order other than that of the `split` line and has no `order=`. So do `run` and `build`, which split a plan first.

## The format

- **Some forms of a plan may change or go away:** [SPEC-PROVISIONAL](../spec/provisional.md) has them, what each of them refuses, and the questions that are open.
- **The instruction set** covers what was needed for transformer inference: [compute instructions](../spec.md#33-compute-instructions-input-state--output-state), [communication](../spec.md#34-communication-instructions), `move` between programs, and `loop`. More [can be added](../extending/instruction.md), but the `moonlet` command reads only those that an `op` line can define.
