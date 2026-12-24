# moonlet show

`moonlet show` prints what a file means. For a plan, that is what every device does:

```console
$ moonlet show examples/matmul-2-chips.system.moonlet
examples/matmul-2-chips.system.moonlet: 2 devices, all do the same

         devices 0 1
load     2 values, 384
compute  1: matmul
ar1      all_reduce y  tok:8 ffn:16, 1024  among 0 1
return   y

in all   nvswitch ×1, gives 1024, makes 1024
held     2048, at ar1
```

With the name of a line, it says why that line is there:

```console
$ moonlet show examples/matmul-2-chips.system.moonlet nvswitch:ar1
nvswitch:ar1  all_reduce y.p → y  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m1 matmul sums over hidden (sum hidden), and hidden is split over
               chip
             ld1 load x, ld2 load W read only the device's piece of hidden
  needed by  the result y must be the complete sum
```

A placement, in its folder:

```console
$ moonlet show examples/llama-mlp --topo two-chips --place two-chips
examples/llama-mlp: model mlp, topology two-chips, placement two-chips
levels: chip 2
divided: ffn:16/chip

mlp
  x : {tok:6, hidden:4} f32 ^
  gate : {ffn:16/chip, hidden:4} f32
  up : {ffn:16/chip, hidden:4} f32
  down : {hidden:4, ffn:16/chip} f32
```

More: [See what each device does](../plan/devices.md), [Find out why a line communicates](../plan/why.md), [See a plan in a browser](../plan/page.md), [Compare placements](../plan/compare.md), [See a run](../pytorch/page.md).

## Options

```console
$ moonlet show --help
moonlet show: what every device does, why a line communicates, or what a model, topology or placement says

usage:
  moonlet show <plan or folder of split> [--device <number>] [--width <columns>]
  moonlet show <plan or folder of split> <instruction> [--from <folder> [--topo <name>] [--place <name>]] [--width <columns>]
  moonlet show <plan or folder of split> … --html <file> [--constants <file>] [--times <file>] [--from <folder> [--topo <name>] … [--place <name>] …]
  moonlet show <folder> --html <file> [--constants <file>] [--topo <name>] … [--place <name>] …
  moonlet show <folder with logs> --html <file>
  moonlet show <folder> [--topo <name>] [--place <name>]
  moonlet show <model or topology>
  moonlet show <model> <topology> <placement>
  moonlet show <file or folder of split> --text

  --device <number>   one device, step by step
  --from <folder>     where the plan was compiled from: also in which line of the placement the split was asked for
  --topo <name>       the topology, if the folder has several
  --place <name>      the placement, if the folder has several
  --width <columns>   how wide the text may be, 80 if this is left out
  --html <file>       write a page for a browser instead: what every device has, and when it does what
  --constants <file>  the speeds of the devices and links, for the times on the page; without them it only has the order
  --times <file>      what moonlet run --times has printed for this plan, for measured times on the page
  --text              only the text of the file in canonical form; for a folder, the plan that its programs make

A plan or a folder of split: what every device does, with shapes, bytes, memory, and with whom it communicates.
With the name of a line, such as bus:ar1: what the value is like before it, what made it so, and who needs it to be different.
A folder with a model, topologies and placements: which of them fit together. With --topo or --place: how the placement divides every axis.
With --html, several plans of one model come below each other, on one time. A folder is compiled for that, once for each --place or --topo.
A folder with the logs of a run, rank0.log and so on, which moonlet.torch of the Python package writes: what each rank had and did, what stands out, and what the logs do not say. No plan is needed for that; moonlet follow compares with one.
A model: one computation in each line. A topology: its levels, binaries and text.
```

## What the tables say

The tables are for people, and their layout may change.

- **The plan is checked first.** With a mistake, or a device that does not exist, the exit code is 1.
- **Shapes** are those of one device. `ffn:4(16)` is 4 of 16 cells, and `a:2(6▹8)` a piece of 6 cells padded to 8. With `..`, only an upper bound is known, and all bytes are the most that there can be.
- **Memory** is what is there while a line runs, its results included, as `moonlet check --memory` counts it ([SPEC 3.10](../../SPEC.md#310-memory-provisional)). A shared memory has the bytes of all its devices. Without `memory` lines, `held` counts the values of the device.
- **Bytes.** `gives` and `holds` are what one device has before and after the line, not the traffic of an algorithm, which [`moonlet-cost`](../cost.md) estimates. `in all` adds up both.
- **All devices.** Devices with the same program share a column. Two rows without a common communication between them say nothing about which comes first.
- **Layers.** Lines that differ only in the number of the layer are shown once, with the bytes of the first round. A line below says if later rounds differ.
- **Loops over pieces** ([SPEC 1.7](../../SPEC.md#17-loops-provisional)) are shown once, between two rules, with the bytes of round 0, or the most of all if [rounds overlap](../placements/loops.md#rounds-that-overlap). *Another piece in every round of i* marks what `/i` cuts. The number of steps and `in all` count every round. If such a loop is repeated for every layer, each one is shown by itself.
- **Width.** Long names are cut to fit, and shapes never.

## Why a line is there

The instruction is written as in the file, `bus:ar1`. If that is not enough, add the program, `train/nvswitch:ar1`; the round of a loop over layers, `nvswitch:ar1@3`; or the loop over pieces, `lp2/nvswitch:ar1`.

- **Where the answer is from.** Only the types, the rules of the instructions, and which line reads which value. No instruction is known by its name.
- **state.** `+core`: each core has a part of a sum. `tok:8/board`: each board has a piece of the axis. For `send`: which devices have the value.
- **made by.** The lines that sum over a split axis, those that keep it, and those where it was split.
- **needed by.** The lines that need the complete sum or the whole axis, and the result. A reader that needs less is named too. That a returned value is whole is a fact about the file and not a rule.
- **Loops over pieces** ([SPEC 1.7](../../SPEC.md#17-loops-provisional)). *state* names the pieces of a device and those of a round, and only the first can be a reason to communicate.
- **begins at,** only with `--from`: the line of the placement that asked for the split. If the placement does not divide that input like this, the answer is `no line`. There is a warning if it divides any input in another way than the file, or if the models may differ. Another model or other devices are refused.
- **For `send` and `move`,** only the lines next to them are named. `ffn → (chip·node)`, which only numbers the pieces, is not.
- **Refused,** with the reason and exit code 1: a file with violations, `broadcast`, `scatter`, and lines that do not communicate.
