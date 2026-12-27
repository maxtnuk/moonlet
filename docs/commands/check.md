# moonlet check: find mistakes in a file

`moonlet check` says whether a file keeps the rules. For a plan, these are all rules of the specification, and that the text prints back unchanged:

```console
$ moonlet check examples/matmul-2-chips.system.moonlet
examples/matmul-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
```

In Python, [`Plan.of`](../comparing.md) looks at the rules of a plan, and `placement.compile()` at the rest.

In [`matmul-2-chips-broken.system.moonlet`](../../examples/matmul-2-chips-broken.system.moonlet), the `matmul` claims that its result is already whole (`^` instead of `+chip`):

```console
$ moonlet check examples/matmul-2-chips-broken.system.moonlet
examples/matmul-2-chips-broken.system.moonlet: 4 instructions, 2 violations, 0 notes
  violation OP2  chip:m1 (line 8): `matmul` of these inputs gives `{tok:8, ffn:16} f64 +chip`, but the line says `{tok:8, ffn:16} f64 ^`
    help: write `y.p : {tok:8, ffn:16} f64 +chip`
  violation AR1  nvswitch:ar1 (line 9): the input must have `+chip`, the partial sum to reduce: `{tok:8, ffn:16} f64`
  1 of these can come from the first
```

- `OP2` and `AR1` are names of rules in the [specification](../spec.md#3-rules).
- Violations that can come from others stand last. Here, the `all_reduce` is right, and has nothing to add up only because of the line before it.
- *Notes* are points on which the specification is undecided.

[Devices with several memories](../plan/memory.md) has an example of `--memory`. What is checked of models, topologies and placements is in the table of [files](../commands.md#files), and the exit codes are [those of all commands](../commands.md#exit-codes).

## Options

```console
$ moonlet check --help
moonlet check: whether files keep the rules: models, topologies, placements, plans, and folders of split

usage:
  moonlet check <file or folder> … [--memory] [--json]
  moonlet check <folder> [--topo <name>] [--place <name>] [--json]

  --memory        for a plan, also what is in every memory when it is fullest
  --topo <name>   the topology, if the folder has several
  --place <name>  the placement, if the folder has several
  --json          the answer as JSON on standard output, and the text for people on standard error

A plan must keep the rules of docs/spec.md and docs/spec/provisional.md, and print back unchanged. The programs of a folder must also make its plan.
A folder with a model, topologies and placements: all of them, and that every placement fits one of the topologies. --topo and --place pick some.
A placement is checked with the model and the topologies that are given with it. Some mistakes are only found by moonlet compile.
The exit code is 1 if a rule is broken or a text cannot be read.
```

## JSON

With `--json`, standard output has only JSON. The text goes to standard error:

```console
$ moonlet check examples/matmul-2-chips-broken.system.moonlet --json 2>/dev/null
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 2, "rules": {"OP2": 1, "AR1": 1}}, "notes": {"n": 0, "rules": {}}}
```

`differ` counts the files that print back in another way. If there is a model, a placement or a folder, `mistakes` and `warnings` are there too.

**It checks that the text fits together, not that it is what you meant:** [what it does not find](../limits/compiler.md#the-verifier).
