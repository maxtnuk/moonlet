# Commands

| Command | Purpose |
|---|---|
| [`moonlet compile`](commands/compile.md) | make an IR file from a model, a topology and a placement |
| [`moonlet check`](commands/check.md) | check IR files, models, topologies, placements, and folders of `split` |
| [`moonlet show`](commands/show.md) | print [what each device does](plan/devices.md), [why a line communicates](plan/why.md), or what a model, topology or placement says |
| [`moonlet same`](commands/same.md) | [check without running anything](comparing.md#does-it-compute-what-the-model-says) that an IR file computes what its model says; or [run two IR files](comparing.md#are-the-values-the-same) with the same inputs, and compare the results |
| [`moonlet follow`](commands/follow.md) | [compare the logs of a PyTorch program](pytorch.md) with an IR file |
| [`moonlet split`](commands/split.md) | write [one program per device](running.md#one-program-per-device) |
| [`moonlet run`](commands/run.md) | [run a system](running.md#running-the-programs), one process per device, or one device alone; [`--times`](comparing.md#where-the-time-goes) measures how long each instruction takes, on this computer |
| [`moonlet build`](commands/build.md) | make [an executable](running.md#executables) for each device |
| [`moonlet-cost`](../crates/compiler/cost/README.md) | print facts about each instruction (`--facts`), or estimated times (`--constants <file>`) |

`moonlet` lists its commands, and `moonlet <command> --help` prints the options of one. `moonlet-cost` is a program of its own: `cargo install --locked --path crates/compiler/cost`.

What these pages say is what the tools do today, and may change.

## Files

`moonlet check` and `moonlet show` see from the end of a name what a file is:

| | `moonlet check` | `moonlet show` |
|---|---|---|
| `.system.moonlet` | the rules of the specification, and that the text prints back unchanged | [what each device does](commands/show.md#what-the-tables-say), or [why a line is there](commands/show.md#why-a-line-is-there) |
| a folder of `moonlet split` | that the programs fit together and make its system file; and that file | the same |
| [`.logical.moonlet`](../crates/frontend/logical/README.md) | names, axes and sizes | one computation in each line |
| [`.topo.moonlet`](../SPEC.md#12-the-system-file) | whether its lines fit together | its levels and binaries, and the text |
| [`.place.moonlet`](../crates/compiler/compile/README.md) | the three files together, but without compiling | how every axis is divided |

- **`moonlet show --text`** prints only the text in canonical form. For a folder, that is the system file which its programs make.
- **The last line of `moonlet check` is JSON**: `files`, `instrs`, `parse_errors`, `differ` (files that print back in another way), `violations` and `notes`. If there is a model, a placement or a folder, `mistakes` and `warnings` are there too.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | good: the rules are kept, both are the same, the run ended |
| 1 | not good: a rule is broken, a text cannot be read, something differs or cannot be told, a run failed |
| 2 | wrong usage, or a file that cannot be opened |
