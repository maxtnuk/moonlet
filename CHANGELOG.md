# Changelog

Only what a user notices. The format of the files and the Python package can change in any release before 1.0.

## 0.1.0, not released yet

The first version.

- **Check PyTorch code.** `moonlet.torch.Recorder` records one call of a layer on several ranks, and `plan.follow` compares it with a plan. The answer is `matches`, `different` with the line, `looks equal` or `unclear`.
  A bias or another step on the other side of an `all_gather` is right, with a note if a rank then needs more or less of the bias than in the plan.
- **Write a model, the devices and a placement in Python.** `placement.compile()` makes one plan for all devices from them, or says which line does not fit.
  Inputs and weights that say no element type are `f32`, or `bf16` with `Model(…, default_dtype=bf16)`.
  Links between single devices are pairs of numbers, `.edges([(0, 1), (2, 3)], "nvlink", bw=900)`, and `.add` adds switches and network cards that they go through.
- **Use an operation of your own in a model:** `@op` above a function whose head has the shapes, `def floor[*rest](x: {*rest}) -> {*rest}: ...`. A device program computes it.
- **Prove that a plan computes what its model says,** for all inputs and without running it: `plan.same`.
- **See a plan, or a run, in a browser:** `plan.show` and `show`. A page is one file. Without times, it has lines that could run together one above the other. `print(plan)` says in a few lines what each device has, with the element types, and what it computes and sends.
- **Save the text** of a model, a topology, a placement or a plan, and the speeds in a `Hardware`: `save(path)`. A file with something else stays, with `FileExistsError`, if there is no `overwrite=True`.
- **Run a plan** on the CPU of one computer, with a process for each device: `plan.start`. Each reads only its own piece of an input, also if the size does not come out even.
- **The command `moonlet`** does the same with text files, whose format is in the [specification](docs/spec.md). With `--json`, `check`, `same` for two plans and `run --times` print JSON for another program, and nothing else on standard output. Forms that may change or go away are in [SPEC-PROVISIONAL](docs/spec/provisional.md).

Experiments, which may change most or go away: estimated times (`moonlet.cost`), loops in a plan (`--loops`), executables (`moonlet build`) and the example for an NVIDIA GPU.

**Changed in the text of plans.** A file with the old text is refused, and the error says what to write:

| Before | Now |
|---|---|
| `split chip = chip⟨4⟩ × chip⟨2⟩` and `+chip⟨4⟩` | `split chip = chip.a:4 × chip.b:2` and `+chip.a` |
| `all_reduce y.p group=chip`, if `y.p` is only `+chip.a` | `all_reduce y.p group=chip.a` |
| `f32 ^ @node:0`, `f32 ^node @node:0` and, for all levels, `f32 ^node ^chip` | `f32 ^chip @node:0`, `f32 @node:0` and `f32 ^`: every level is written once |

**Changed in the text of models,** and in Python: `rotate_half(x, axis=hd)` is now `rotate_half(x, over=hd)`, as `softmax` has it. The error says so. A plan still has `axis=`.

What does not work yet is in [Limits](docs/limits.md).
