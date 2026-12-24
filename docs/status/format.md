# Limits of models and plans

What a model or a plan cannot say yet, and what may change.

- **It may change** in any release.
- **Provisional first steps** are the line `split chip = chip⟨4⟩ × chip⟨2⟩`, which uses one level as several digits ([SPEC 1.3](../../SPEC.md#13-one-level-used-as-several-digits-provisional)), several programs in one file ([1.4](../../SPEC.md#14-several-programs-in-one-file-provisional)), `op` lines ([1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)), loops ([1.7](../../SPEC.md#17-loops-provisional)), the memory of a device ([3.10](../../SPEC.md#310-memory-provisional)), and the files of `moonlet split` ([`moonlet split`](../commands/split.md#the-folder)).
- **10 questions are open** ([SPEC 6](../../SPEC.md#6-open-questions)).
- **The instruction set** covers what was needed for transformer inference: [compute instructions](../../SPEC.md#33-compute-instructions-input-state--output-state), [communication](../../SPEC.md#34-communication-instructions), `move` between programs, and `loop` for repeated layers, for tokens that change a state one after the other, and for going through a value piece by piece.
- **A mixture of experts** computes every token in every expert, and `topk` chooses what counts. To compute only the chosen experts takes an instruction of your own.
- **A KV cache** is an input and a result: `update` writes new entries, and the new cache is returned. It leaves and enters a program as a file, or [stays on the devices](../../crates/runtime/device/README.md#devices-that-stay) of a [Python](../python/run.md) or Rust program that runs it once for every token.
- **Convolution and pooling** are written with [`window`](../models/windows.md), which copies: one of 3 × 3 is 9 times as large as its value.
- **No training.** There are no backward passes, gradients, losses or optimizers, in a model or in the IR.
- **More instructions** [can be added](../extending/instruction.md), also for communication, but the `moonlet` command reads only those that an `op` line can define.
