# moonlet compile: make a plan

`moonlet compile` makes a plan from a folder with a model, and with topologies and placements for it:

```console
$ moonlet compile examples/llama-mlp --topo two-chips --place two-chips -o plan.system.moonlet
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
```

The plan ends with:

<!-- run: tail -n 4 plan.system.moonlet -->
```console
  chip:e2: mul wide_silu[tok, ffn/chip], wide_dot_2[tok, ffn/chip] → wide : {tok:6, ffn:16/chip} f32  after(chip:e1, chip:m2)
  chip:m3: matmul wide[tok, ffn/chip], down[hidden, ffn/chip] contract=ffn → mlp.p : {tok:6, hidden:4} f32 +chip  after(chip:e2, chip:ld4)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:6, hidden:4} f32 ^  after(chip:m3)
  return mlp
```

This folder has two topologies and two placements, so the command says which. If something is missing or not clear, it says what is there, and gives a command that works. Without `-o`, the plan goes into the folder `output` in the folder itself.

What a placement can say, and what the compiler makes of it, is in [Write a placement](../placements.md).

## Options

```console
$ moonlet compile --help
moonlet compile: a plan from a model, a topology and a placement

usage:
  moonlet compile <folder> [--topo <name>] [--place <name>] [-o <new plan>] [--print-after <pass>] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]
  moonlet compile <model> <topology> <placement> …
  moonlet compile --list-passes

  --topo <name>         the topology, if the folder has several
  --place <name>        the placement, if the folder has several
  -o <new plan>         where it goes, or - to print it; for a folder, output/<placement>.system.moonlet in it if this is left out
  --print-after <pass>  also print the program after this pass, or after all
  --stop-after <pass>   give the program after this pass
  --loops               keep layers that are alike as a loop
  --times               how long every pass takes
  --threads <number>    for compiling; the result does not depend on it
  --no-same             do not compare the result with the model
  --list-passes         the names of the passes

A folder has one model, and topologies and placements for it. The ends of the names say what each file is:
  <name>.logical.moonlet  the model: what is computed
  <name>.topo.moonlet     a topology: which devices there are. If there are several, --topo <name> says which
  <name>.place.moonlet    a placement: what is divided over which devices. If there are several, --place <name> says which
Files in folders below are not read. The three files can also be given themselves, in any order.

The result is compared with the model as moonlet same does. If it computes something else it is not written, and if that cannot be told there is a warning.
What happens on the way goes to the standard error.

The plan of a folder goes into the folder output in it, as <placement>.system.moonlet, or as <placement>.<topology>.system.moonlet if there are several
topologies and this one has another name. The name of the file is printed. It is replaced when it is compiled again, but not if somebody changed it.
The plan of three files is printed.
```

## The result is compared with the model

`moonlet compile` writes a plan only if it computes what the model says. It finds this out [without running anything](../comparing/model.md), with code that is not a part of the compiler ([`moonlet-same`](../../crates/compiler/same/README.md)).

- If the plan computes something else, that is a mistake of the compiler. The message has the first line that is wrong, nothing is written, and the exit code is 1.
- If it cannot be told, there is a warning and the plan is written. Without [pieces](../placements/in-pieces.md) a plan has the lines of the model, so then a line that cannot be compared is a mistake too.
- `--no-same` leaves the comparison out.

## Passes

```console
$ moonlet compile --list-passes
flatten: logical file → logical IR
conditions: logical IR → logical IR
divide: logical IR → divided IR
exchange: divided IR → divided IR
locate: divided IR → divided IR
loops: divided IR → divided IR
lower: divided IR → plan
time: plan → plan
```

- `conditions` writes the `where` of a `rename` as instructions.
- `divide` says what every device has of each value.
- `locate` says which devices have it if the layers are divided, and what they send.
- `loops` says which layers become a loop.
- `lower` writes the instructions.
- `time` computes an axis [in pieces, one after the other](../placements/in-pieces.md), if the placement asks for it.

`--print-after` and `--stop-after` show the program on the way, and `--threads` never changes the result, not a byte. The comment at the top of each [pass](../../crates/compiler/compile/src/passes) has an example of the program before and after it.
