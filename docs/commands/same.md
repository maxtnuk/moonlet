# moonlet same: compare a plan with its model

`moonlet same` says whether a plan computes what a model says, or what another plan does:

```console
$ moonlet same examples/two-products examples/two-products.system.moonlet
examples/two-products: model product, topology two-chips, placement two-chips
same
$ moonlet same examples/matmul-2-chips.system.moonlet examples/matmul-2-chips-ffn.system.moonlet --random 1 | head -1
seed 1: looks equal
```

In Python, [`Plan.same`](../comparing.md) compares a plan with a model. [Two plans](same-plans.md) are only run by this command.

## Options

```console
$ moonlet same --help
moonlet same: whether a plan computes what a model says, or what another plan does

usage:
  moonlet same <folder> <plan> [--topo <name>] [--place <name>] [--assume <instruction>] …
  moonlet same <model> <topology> <placement> <plan> [--assume <instruction>] …
  moonlet same <reference plan> <changed plan> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>] [--json]

  --topo <name>           the topology, if the folder has several
  --place <name>          the placement, if the folder has several
  --assume <instruction>  take the result of an instruction that the model does not have for the value of the model with that name
  --inputs <folder>       the whole inputs, as .npy files
  --random <seed>         random inputs, or several sets of them: 1,2,3
  --tolerance <number>    how far a cell may be off, for a largest cell of 1
  --json                  the answer as JSON on standard output, and the text for people on standard error

With a folder that has a model, or with the files that moonlet compile takes: the plan is compared with the model, without running anything. The answer is same, different or unclear, with the reason. The exit code is 0 only for same.
With --assume it also prints what these instructions must compute for that.
With two plans: both are run, so equal results are no proof. The answer is looks equal, different, nothing proven or not compared. The exit code is 0 only for looks equal.
```

## The answer for two plans

- **Tolerance.** A cell may be off by **r × the largest cell of the result of the reference**. r is 10⁻¹⁰, or the number given. If something is computed in a type with fewer digits, it is larger: 3·10⁻⁵ for `f32`, 0.8 % for `f16`, 3 % for `bf16`. Results of whole numbers must be equal. This leaves room for rounding, and is no proof: a mistake with a smaller effect passes.
- **Answers.** `looks equal`, `different`, `nothing proven`, or `not compared` if the plans do not fit together or one did not run. The exit code is 0 only for `looks equal`, 1 for the others, and 2 for wrong usage or a file that cannot be opened.
- **Nothing proven** means that many wrong programs would look equal too: NaN or the same infinity on both sides, all cells 0 or all the same, no cells, or more than one cell in 100 that passes only because another one is much larger.
- **The first value that differs.** After `different`, both run again, and values with the same name, axes and sizes are compared in the order of the reference. A name can mean something else in the changed file, so this is a hint.

## Details for two plans

- **What must agree.** The inputs (names, axes in the same order, whole sizes, element types) and the names of the returned values. If not, nothing is run. How values are split, and how many devices there are, can differ.
- **Random inputs.** Cells between −1 and 1, or whole numbers from −128 to 127 for `i32` and `i64`. The same seed gives the same inputs.
- **Random ids.** An input that is the `ids` of a `lookup` or an `update` gets numbers of rows. This also works if it is only moved, cut or converted before that. If the ids are computed in another way, the run stops at the first number that is no row.
- **`--json`** prints only JSON on standard output, and the text on standard error: `result`, `why`, `value` (the returned value that is furthest off), `largest_difference`, `at` (seed, cell, both numbers), `allowed`, `same_bits`, `hidden_cells` (cells that pass only because of larger ones), `first_different`, `notes`, `tolerance`, `seeds`. For `not compared` there are only `result`, `why`, `tolerance` and `seeds`. NaN and infinity are strings.
- **Files** are in the folder for temporary files (`TMPDIR`), and are removed at the end.
