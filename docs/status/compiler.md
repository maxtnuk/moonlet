# Limits of the compiler

What `moonlet compile` does not do.

- **It looks for no better placement.** It does what the placement says, or says why it cannot.
- **It gathers in the middle of a program by a fixed rule**, and says so with the bytes ([more](../placements/gathering.md)). A placement can say it for single values: `k → whole`, `k → chip: whole` over one level, or `a → chip: h` to divide a value again. There is no `all_to_all`: every device first gets all of the value. It does not exchange only the edges of a divided image or sequence for a `window` either: every device gets all windows.
- **Every group of a level must have the same number of devices.**
- **It does not say how to go round a ring.** A level is joined through a switch, or, with `ring`, `line` or `full` at the end of its line, only between neighbours or each with each ([SPEC 1.2](../../SPEC.md#12-the-system-file)). A grid is a level for each direction. Faster links that join equal parts of a level are used first, in stages. The program says which devices take part, not in which order they pass the data on; that is up to whatever runs it. Links that are neither of these, such as a twisted torus, can be written with `edge` lines that replace those of the level, but only with another name: then `moonlet compile` stops where the devices must communicate.
- **Returned values are gathered**, unless a line of the placement [keeps them divided](../placements/divided-results.md). `moonlet run` writes them as files either way.
- The [Llama 3 8B example](../../crates/frontend/logical/examples/llama3-8b.logical.moonlet), which has small sizes, with `ffn` divided over two chips, compiles to 1367 instructions without violations, or to 66 with `--loops`. No test runs it.
- **An axis with an upper bound** (`dim tok: ..4096`, [SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts)) works in `moonlet run` and `build`, but not yet in `run --times` and in `same` for two systems. It cannot be an axis of weights or layers, or be taken apart, put together with others, cut into halves or read at one entry.
- **Layers are written one by one** unless `--loops` is given, and the tools write loops over layers out again before they split or count ([more](../placements/loops.md)).
- **A `repeat` over tokens** becomes a loop with `--loops` too, but [not every one](../placements/loops.md). If it gives a value for each token, `moonlet build` and `moonlet-cost` refuse it so far. Without `--loops` they accept the program.
- **It writes no loops that go through a large value piece by piece,** to save memory. They can be written by hand, checked, run and compared, but `moonlet build` and `moonlet-cost` refuse them so far ([more](../plan/loops.md)).
- **It leaves every value in the default memory** and writes no `copy`. If the topology says that an instruction is computed only in another one, it stops.
