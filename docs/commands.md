# Commands

`moonlet` is not in the Python package: [install it](install.md#the-command-moonlet) with `cargo`. With only the package, [`print(plan)` and `plan.show`](plan.md) say what each device has and does.

| Command | Purpose |
|---|---|
| [`moonlet compile`](commands/compile.md) | make a plan from a model, a topology and a placement |
| [`moonlet check`](commands/check.md) | check plans, models, topologies, placements, and folders of `split` |
| [`moonlet show`](commands/show.md) | print [what each device does](plan/devices.md), [why a line communicates](plan/why.md), or what a model, topology or placement says; or write a page for a browser, of [a plan](plan/page.md) or of [the logs of a run](pytorch/page.md) |
| [`moonlet same`](commands/same.md) | [check without running anything](comparing/model.md) that a plan computes what its model says; or [run two plans](commands/same-plans.md) with the same inputs, and compare the results |
| [`moonlet follow`](commands/follow.md) | [compare the logs of a PyTorch program](pytorch.md) with a plan |
| [`moonlet run`](commands/run.md) | [run a plan](running.md), one process per device, or one device alone; [`--times`](running/times.md) measures how long each instruction takes, on this computer |
| [`moonlet-cost`](cost.md) | print facts about each instruction (`--facts`), or estimated times (`--constants <file>`) |

To take a plan to another runtime:

| Command | Purpose |
|---|---|
| [`moonlet split`](commands/split.md) | write one program per device |
| [`moonlet build`](commands/build.md) | make [an executable](commands/build.md#what-is-in-one) for each device |

They write next to the plan, into the folder `output`. `moonlet run` needs neither.

`moonlet` lists its commands, and `moonlet <command> --help` prints the options of one. `moonlet-cost` is a program of its own: `cargo install --locked --path crates/compiler/cost`.

What these pages say is what the tools do today, and may change.

## Files

A folder can have one model, with several topologies and placements for it. `compile`, `same`, `show` and `check` take the folder. If something is missing, or if there are several, they say what is there and what to write: [`--topo` and `--place`](commands/compile.md#options).

`moonlet check` and `moonlet show` see from the end of a name what a file is:

| | `moonlet check` | `moonlet show` |
|---|---|---|
| `.system.moonlet` | the rules of the specification, and that the text prints back unchanged | [what each device does](commands/show.md#what-the-tables-say), or [why a line is there](commands/show.md#why-a-line-is-there) |
| a folder of `moonlet split` | that the programs fit together and make the plan; and the plan | the same |
| [`.logical.moonlet`](models.md) | names, axes and sizes | one computation in each line |
| [`.topo.moonlet`](topologies.md) | whether its lines fit together | its levels and binaries, and the text |
| [`.place.moonlet`](placements.md) | the three files together, but without compiling | how every axis is divided |

- **`moonlet show --text`** prints only the text in canonical form. For a folder, that is the plan which its programs make.
- **The last line of `moonlet check` is JSON**: `files`, `instrs`, `parse_errors`, `differ` (files that print back in another way), `violations` and `notes`. If there is a model, a placement or a folder, `mistakes` and `warnings` are there too.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | good: the rules are kept, both are the same, the run ended |
| 1 | not good: a rule is broken, a text cannot be read, something differs or cannot be told, a run failed |
| 2 | wrong usage, or a file that cannot be opened |
