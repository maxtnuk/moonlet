# More about plans

To run a plan, or to see it in a browser, [Read a plan](../plan.md) is enough. Read these pages if you want to understand every line of one, or write one by hand.

| You want to know | Read |
|---|---|
| how to change a line, and whether the plan is still right | [Change a plan by hand](../plan/change.md) |
| what each part of a line means | [The text of a plan](../files/plan.md) |
| why there is an `all_reduce` | [Find out why a line communicates](../plan/why.md) |
| what one device does, step by step | [See what each device does](../plan/devices.md) |
| what each kind of communication does, on a small plan | [Kinds of communication](../plan/communication.md) |
| whether it fits into the memory | [Devices with several memories](../plan/memory.md) |
| how a value is computed in several rounds | [Loops over pieces](../plan/loops.md) |
| whether a file is right | [`moonlet check`](../commands/check.md) |

## What a plan can do in Python

`placement.compile()` gives a `Plan`, the same plan that `moonlet compile` writes. `print` shows [what each device has and does](../plan.md#without-a-browser). It has the `text`, [`save(path)`](../plan/change.md#your-file-is-kept), `warnings`, [`gathers`](../placements/gathering.md), `show("mlp.html")` for [a page](../plan/page.md), and [`start`](../running/tokens.md) to run it. If it computes something else than the model, which is a mistake of the compiler, `compile` raises `RuntimeError`. `compare=False` leaves [this comparison](../commands/compile.md#the-result-is-compared-with-the-model) out.

| You want to know | Write | Read |
|---|---|---|
| whether a plan that was changed keeps the rules | `plan = Plan.of(Path("changed.system.moonlet"))` | [Check that a plan still computes the same](../comparing.md) |
| whether it still computes what the model says | `plan.same(model)` | [Compare a plan with its model](../comparing/model.md) |
| whether a run in PyTorch did what it says | `plan.follow("run", inputs="inputs")` | [Check a PyTorch layer, step by step](../pytorch.md) |
| how several plans differ | `show({"a": a, "b": b}, "both.html")` | [Compare placements](../plan/compare.md#on-one-page) |
| what a run did, without a plan | `show("run", "run.html")` | [Draw what your PyTorch code did](../pytorch/page.md) |

`same` and `follow` give an `Answer`. `print` shows it, and it is true only if it is a proof: `assert plan.same(model)`. `Plan` and `Answer` are in `moonlet.model`, and `show` is in `moonlet.view`.

## All marks

[The text of a plan](../files/plan.md#the-state-of-a-value) explains the first ones. A type can have:

| Mark | Meaning |
|---|---|
| `hidden:4/chip` | divided over the chips |
| `hidden:4/(node·chip)` | divided over both levels. The first one counts most: node 0 has the first half |
| `ffn:16▹18/chip` | 16 entries, [padded](../placements/uneven.md) with zeros to 18, so that 3 chips can divide them |
| `tok:..4096` | at most 4096. The size is [found in the inputs](../models/open-sizes.md) when the program starts |
| `tok:..4096▹×8` | the same, padded with zeros to a multiple of 8 |
| `+chip` | a part of a sum over the chips |
| `^` | whole, on every device |
| `^chip` | whole, on every chip of a node |
| `@node:0` | only there in node 0 |

A value can have a mark for each level: `{tok:8/node, ffn:16} f64 +chip` is divided over the nodes, and within a node it is a part of a sum. A state follows from the instruction and what it reads. `silu` of a part of a sum is refused: `silu(a) + silu(b)` is not `silu(a + b)`, so the parts must be added up before.

[SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state) has the state that every instruction gives, and what it computes. The exact rules are in the [specification](../../SPEC.md).
