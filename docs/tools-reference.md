# Tools reference

The files and the exact behaviour of `moonlet show`, `why`, `split`, `join`, `run`, `build`, `compare`, `follow` and `time`. For how to use them, with examples, see [Running](running.md) and [Comparing](comparing.md).

**All of this is provisional.** It describes what the tools do today, and may change. Numbers in parentheses, such as (1.4), are sections of the [specification](../SPEC.md).

## All commands

| Command | Purpose |
|---|---|
| [`moonlet logical`](../crates/frontend/logical/README.md) | check a model, and print it with one computation in each line |
| [`moonlet topo`](../SPEC.md#12-the-system-file) | check a topology, and print it in canonical form with its levels and binaries |
| [`moonlet compile`](../crates/compiler/compile/README.md) | make an IR file from a model, a topology and a placement |
| [`moonlet check`](reading-the-ir.md#checking-a-file) | check IR files |
| [`moonlet show`](reading-the-ir.md#what-each-device-does) | print what each device does: shapes, bytes, memory, and with whom it communicates |
| [`moonlet why`](reading-the-ir.md#why-a-line-communicates) | say why a line communicates |
| [`moonlet same`](comparing.md#does-it-compute-what-the-model-says) | check without running anything that an IR file computes what its model says |
| [`moonlet follow`](pytorch.md) | compare the logs of a PyTorch program with an IR file |
| [`moonlet compare`](comparing.md#are-the-values-the-same) | run two IR files with the same inputs, and compare the results |
| [`moonlet time`](comparing.md#where-the-time-goes) | measure how long each instruction takes, on this computer |
| [`moonlet split`, `moonlet join`](running.md#one-program-per-device) | write one program per device, and check that such programs join back to the IR file |
| [`moonlet run`](running.md#running-the-programs) | run such programs, one process per device, or one device alone |
| [`moonlet build`](running.md#executables) | make an executable from each such program |
| [`moonlet-cost`](../crates/compiler/cost/README.md) | print facts about each instruction (`--facts`), or estimated times (`--constants <file>`) |

`moonlet` without arguments prints the options of all its commands. `moonlet-cost` is a program of its own: `cargo install --locked --path crates/compiler/cost`.

## Showing a plan

```text
moonlet show <folder or system file> [--device <number>] [--width <columns>]
```

It prints tables for people, and nothing is run. [Reading the IR](reading-the-ir.md#what-each-device-does) has examples. The layout may change, so a program should not read it.

- **Input.** A system file, or a folder of `moonlet split`. Both are checked first, and a mistake is reported instead of shown. The exit code is then 1, as for a device that does not exist.
- **Shapes** are those of one device. `ffn:4(16)` is 4 of 16 cells, and `ffn:4` is all of them. `a:2(6▹8)` is a piece of 6 cells padded to 8. With `..`, only an upper bound of the size is known before the start, and all bytes are the most that there can be.
- **Memory** is counted as `moonlet check --memory` counts it (3.10): what is there while a line runs, its results included. A shared memory has the bytes of all its devices. Without `memory` lines in the topology, `held` counts the values of the device without a limit.
- **Repeated lines.** Lines that differ only in the number of the layer are shown once, also if they are written out in the file. The first round may read other values and the last one may make values with other names; a line below says so. The bytes in the memories are those of the first round, and the heading says if they are other ones later. If a single line is repeated, as `load` often is, they are those after its last round.
- **All devices.** Devices with the same program share a column. Rows are in an order that fits all programs; two rows without a common communication between them say nothing about time. `in all` adds up what one device gives to and gets from each kind of link: the sizes of its values before and after, not the traffic of an algorithm, which [`moonlet-cost`](../crates/compiler/cost/README.md) estimates.
- **Loops over pieces** ([SPEC 1.7](../SPEC.md#17-loops-provisional)). The lines of one round are shown once, between two rules, and indented. Texts below the loop say what goes from round to round and what becomes of the values that it yields. A piece of a round is not one of a device: *another piece in every round of i* marks what `/i` cuts, and `its cells` has only what the devices divide. The bytes are those of round 0. The heading says if other rounds have other ones, and a line below the loop how much is there at most in which round. In a loop inside of another one, that is for the first round of the outer one. The number of steps and `in all` count every round.
- **Not done:** if a loop over pieces is itself repeated for every layer, each one is shown by itself.
- **Width.** 80 columns, or those of `--width`. Long names are cut in the middle, and columns that do not fit side by side are below each other. Shapes are never cut, so a very long one can make a line wider.

## Why a line is there

```text
moonlet why <system file> <instruction> [--place <placement>] [--width <columns>]
```

The instruction is written as in the file, `bus:ar1`, with its program in front if two programs have that name: `train/nvswitch:ar1`. In a loop over layers, it needs the number of a round: `nvswitch:ar1@3`. If two loops over pieces have a line with that name, the loop comes in front: `lp2/nvswitch:ar1`. [Reading the IR](reading-the-ir.md#why-a-line-communicates) has an example. The layout may change.

- **Where the answer is from.** The types before and after the line, the lines that read each value, and the rules of the instructions. A device digit, such as `core`, is followed back from the value to the lines where its axis was split. Then it is followed on: would the next line obey the rules if the value were as before? No instruction is known by its name.
- **state.** `+core` is a sum of which each core has a part, and `tok:8/board` an axis of which each board has a piece. For `send`, it is which devices have the value.
- **made by.** The lines that sum over a split axis, those that keep it, and those where it was split. Digits with different reasons are answered one by one.
- **needed by.** The lines that need the complete sum or the whole axis, and the result. A reader that needs less is named with what it reads. That a returned value is whole is a fact about the file, not a rule: it may be split (SPEC 6.2).
- **Also:** `switch_reduce`, stages (`group=chip[{0 1}{2 3}]`), several levels one after the other, `send`, and `move` between programs. For `send` and `move`, only the lines next to them are named.
- **Loops over pieces** ([SPEC 1.7](../SPEC.md#17-loops-provisional)). A value is followed into the rounds and out of them, through what the loop carries and yields. `/chip` is a piece of a device and `/i` one of a round, and only the first one can be a reason to communicate. For a line in a loop, *state* names both: `h:16/chip: each chip has 1 of 4 pieces of h`, and `a:64/i: every round of i takes 1 of 8 pieces of a`. Two reasons exist only there: the next round begins with a value that must be whole, or the loop could not put its rounds together, because pieces of devices would be inside of them.
- **begins at,** only with `--place`: the line of the placement that asked for the split, as in the errors of `moonlet compile`. Each input that a digit was followed back to is looked up under its own name. So other names on the way do not matter, and there can be several lines. For `send`, it is the line that divides the layers.
- **A placement that does not fit.** The file can be changed by hand, or be from another placement. A line is given only if it divides that axis of that input over exactly these digits; otherwise the answer is `no line`, and what the placement says instead. If any input is divided in another way, there is a warning. Another model or other devices are refused. The model is compared as by [`moonlet same`](../crates/compiler/compile/README.md#the-result-is-compared-with-the-model), and if that cannot tell, there is a warning too.
- **Not said:** the line `ffn → (chip·node)`, which only numbers the pieces.
- **Refused,** with the reason and exit code 1: a file with violations, `broadcast` and `scatter` (SPEC has no rule yet for their values), and lines that do not communicate.

## Device programs

> **This format may change.** The files are generated from a system IR, which stays the only source. Nobody edits them.

`moonlet split` writes a folder:

| File | Content |
|---|---|
| `system.moonlet` | a copy of the system IR, byte for byte |
| `<name>.prog` | a device program. Devices that do the same share one file |
| `run.plan` | which device runs which program |

```text
program file = "moonlet device program (provisional)" newline
               "source " fingerprint newline
               "levels " level " × " number (", " level " × " number)* newline      all levels, outermost first
               (memory line newline)*                                               those of the topology, as in 1.2
               (split line newline)*                                                as in 1.3
               ("op " definition newline)*                                          those of the system (1.5)
               newline "program" newline ("  " step newline)* ["  return " value (", " value)* newline]
step         = program line of 1.2; in a send, "recv" replaces "send" on the devices that receive
plan file    = "moonlet run plan (provisional)" newline "source " fingerprint newline (device newline)+
device       = "device " number [" " kind] (" " level ":" number)+ " runs " name    every device once, in the order of their numbers;
                                                                                    the kind if the programs of the system have names
fingerprint  = "fnv1a64:" 16 hexadecimal digits, lower case
```

- **Fingerprint.** The 64-bit FNV-1a hash of the bytes of `system.moonlet`. It notices files that were mixed by accident. It gives no security: anyone can make another file with the same value.
- **Device number.** The coordinates are the digits of the device number, outermost level first. With `levels node × 2, chip × 4`, device 6 is chip 2 of node 1.
- **Memories.** The `memory` lines are those of the topology, unchanged. `of` names a level or the device. A name that is not in the `levels` line is that of the outermost group, which all devices share; only one name can be such. With `levels core × 4`, four devices share a `memory dram of chip  dram size=16GiB`, and each may use 4 GiB of it. The `compute` lines are left out, because `moonlet split` has checked them.
- **Which device has which line.** A device has a compute or collective instruction if it holds the output: all devices do, unless the type names owners (`@node:0`). `send` is on the devices at `from`, `recv` on those at `to`; the other coordinates of the two ends are equal, and the output type says which receivers there are. Both keep the instruction name, so they can be paired. `return` is in the programs of the devices that hold the value.
- **Lines are not specialised.** They are those of the system, so a device finds its piece, its group and its peer from the line, the levels and its own coordinates (2, 3.4). The group of a collective are the devices that differ only in the digits of the level that are partial (`all_reduce`, `switch_reduce`) or split the axis (`all_gather`) in the input. They are counted in the order of their numbers, and `order=` refers to that. A device that a stage does not list keeps its value.
- **Named programs** (1.4). Instead of `levels` and `split` lines there is `section <name>`, the program of this device, and then one line for every program of the system: `devices train on chip 0 1  levels chip × 2`, the numbers of its devices in this run and its levels. The devices that some program uses are numbered in the order of the first kind and then the `element` lines, and `run.plan` gives their kind and their coordinates in the topology (`device 2 cpu cpu:0 runs p1`). A `move` is in the programs of the devices that receive it and, with the name of its program in front (`train/pcie:mv1: move …`), in that of the sender. In "levels" and "digits" above, the devices are counted within the program.
- **`after`** is kept unchanged. It can name an instruction that the device does not have; the device does not wait for it.
- **Order.** The lines of every program are in the order of the system (1.2). So all devices follow one common sequence, and blocking communication cannot deadlock: among the instructions at which devices wait, take the first one in that sequence. No device that takes part in it can be past it, and none waits before it, so all of them reach it and it runs. A runtime that overlaps work by `after` must keep the order of communication in some other way.

`moonlet join` accepts a folder only if the fingerprints, levels and definitions agree, `run.plan` has every device once with its kind and coordinates, every line is a line of `system.moonlet` in the same order, every device holds exactly the values that their types say and has them before reading them, all devices of a group and both ends of a `send` have the instruction, and the programs together give `system.moonlet` byte for byte. The programs contain neither the links of the topology nor the order of two instructions that no device has both of; these come from `system.moonlet`.

Not supported yet, and refused by `moonlet split`: a system that breaks a rule, everything outside the core form (1.1), levels whose groups differ in size, stages over only a part of a level, and an instruction added by a program (1.5) that gathers or hands out pieces over several digits in an order other than that of the `split` line and has no `order=`.

## Running device programs

```text
moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
moonlet run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
moonlet run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>
```

The first form starts one process per device with the second form (or, with `--built`, the [executables](#executables)), waits for them, and puts the result together. The second form is one device of a joint run. The third form is one device alone.

- **Execution.** A device executes the lines of its program one after the other, and drops a value after its last use. Before it starts, it checks the folder as `moonlet join` does, asks the backend about every instruction, and compares the shapes of the inputs with the program. `switch_reduce` is not supported: no process stands for a switch.
- **Upper bounds** (`tok:..4096`, [SPEC 1.6](../SPEC.md#16-sizes-that-are-known-when-the-program-starts)). Before it starts, every device reads the heads of all input files with such an axis, and puts the size in the place of the bound. An input with more cells than the bound or none, and two inputs that differ, are errors. The sizes are part of the fingerprint that the devices compare when they meet, and of the one in a recording. So devices with other sizes, and a recording with another size, are refused, with the message about another system.
- **Element types.** All types of [SPEC 3.8](../SPEC.md#38-element-types) can be computed: in `f64`, and each result is rounded once to its type. Devices send the bytes of the type, 2 for a cell of `bf16`. Another type is refused before the start, unless a device program knows it.
- **Inputs.** `<value>.npy` for every loaded value: the whole value, little-endian, C order, as `<f2`, `<f4`, `<f8`, `<i4` or `<i8`. Any of these will do, but a number that the element type of the value does not have is an error, because only `convert` rounds. A device reads only the cells of its own piece. The inputs of a named program are in a folder with its name: `prep/raw.npy`.
- **Device programs.** `--device-program cpu=<file>` starts that file, with the arguments of the second form, for every device whose kind is `cpu`. Only files given like this are used, none is searched for by the name of a kind; a file name without `/` is looked up in `PATH`, as in a shell. All other kinds run in `moonlet` itself, on its CPU backend, or with `--built` as their executables. The first form does not ask such a program beforehand what it can execute; it finds that out itself before it meets the others. A device program made with `moonlet_device::interpret` takes the first form too, without `--built` and `--device-program`; then every device is this program.
- **Results.** For each returned value, device k writes the piece it has to `<value>.device<k>.npy`. The first form also writes `<value>.npy`, the whole value, padding included. A device that has none of a value writes no file for it. The files have the smallest type of NumPy that holds all numbers of the element type: `<f4` for `f32` and also for `bf16`, which NumPy does not have, `<f2` for `f16`. Copies of the same piece must have the same bits. A partial sum cannot be put together.
- **Meeting.** Device 0 listens at the address; port 0 means any free port, and the device prints which one it is. The other devices connect to it, and all compare the fingerprint and the number of devices. A difference, a device that appears twice, and a device that does not appear in time are errors on all devices. A device of another run that connects by mistake to one of the others is ignored; at device 0 it is such a difference.
- **Only loopback addresses are accepted,** because the connections are neither authenticated nor encrypted.
- **Sums.** The first device of the group makes the sum once, in the order that the line says; for `order=any` that is `((x₀ + x₁) + x₂) + …`. So all devices get the same bits. They can differ in rounding from the undivided computation. `moonlet why` says in which order a line adds, `show` names every order but the usual one, and `compare` says where two files add differently if not all bits are equal. `follow` cannot check the order, because a log does not say in which order a library adds, and notes that.
- **Messages** carry the name of their instruction (`nvswitch:ar1`), and in a loop also that of the loop and the round (`nvswitch:lp1_2_ar1`). If a device gets a message of another instruction, that is an error.
- **Failures.** A device that fails tells the others why. If a process dies, whoever waits for it stops with an error that names it. The first form ends the devices that do not stop by themselves within two seconds. A device that hangs without ending is not noticed.
- **No process stays behind.** The first form sets the variable `MOONLET_STOP_ON_EOF` for the processes it starts and keeps their standard input open. A device with this variable ends when its standard input ends, so it ends also if the process that started it is killed. Ctrl-C needs nothing else.
- **Recording.** `--record` writes, for every device, `device<k>/<binary>.<id>.npy` for every communication instruction that gave it a value (`train.pcie.mv1.npy` in a named program; `nvswitch.rs1#2.npy` for the second value that one instruction receives, which none of 1.1 does), and at the end `device<k>/recording.txt` with the fingerprint and the number of the device. `--replay` takes the values from there, ignores what the device sends, and gives the same bits as the joint run if the inputs are the same. The recording does not contain the inputs, so it does not notice other ones.

**Memories.** Values `in` a memory are in ordinary memory, for `moonlet run`, `build`, `compare` and `time` ([SPEC 3.10](../SPEC.md#310-memory-provisional)). One line on the standard error says for which memories: `note: ordinary memory stands for scratch: …`. The standard output is the same as without it. A kind of device with a `--device-program` is not counted: what it does with its memories is for that program to say.

## Executables

```text
moonlet build <folder> -o <new folder> [--moonlet <folder>]
moonlet run <folder> --built <folder> --inputs <folder> --results <new folder> [--record <new folder>] [--timeout <seconds>]
<executable> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>] [--source <fingerprint>]
<executable> --inputs <folder> --results <folder> --device <number> --replay <recording> [--source <fingerprint>]
```

- **What is written.** For every program `<name>.prog` an executable `<name>`, and the folder `rust-source` with a cargo package that has one source file per program. The folder is checked as `moonlet join` does. Instructions that cannot be built are listed, and then nothing is written. If cargo fails, `rust-source` stays, to be looked at.
- **The source.** Each instruction is preceded by its line. Shapes are constants. What depends on the device, namely the cells of its pieces and the members of its groups, is a `match` over the devices that run the program, so the source grows with their number. Computation is written as loops. Communication calls the same transport as the interpreter.
- **Named programs** (1.4) are built like others. The sender of a `move` has one `send` per receiver, with the block that the receiver gets. All programs of the folder are built, so all kinds of devices must do with the instructions that can be built, also a kind for which `--device-program` names another program later.
- **An executable is a [device](#running-device-programs)**: inputs, results, meeting, messages, failures and recordings are the same, and `MOONLET_STOP_ON_EOF` has the same effect. So built and interpreted devices can take part in one run, and one kind can replay a recording of the other.
- **Same bits.** The source goes through the cells in the same order as the interpreter, with the same formulas (3.3), so the results are equal bit for bit.
- **Upper bounds.** The source has a table `SIZES` with all inputs of the system that have an axis with an upper bound. The executable reads the heads of these files before anything else, also those that only other devices load, and refuses the same sizes as `moonlet run`, with the same messages. Numbers that depend on a size are formulas in the source. While it is written, each formula is compared with what the interpreter would use, for several sizes up to the bound; if one does not fit, nothing is built. Code that somebody else adds for an instruction (`moonlet_codegen::Emitters`) cannot have such an axis.
- **What an executable checks.** It contains the fingerprint, the number of devices, and the devices that run its program. It refuses another device number, and with `--source` another fingerprint than its own; `moonlet run --built` gives it that of the folder. It does not read the folder of the programs. Started by hand, it notices devices of another system when they meet.
- **Finding Moonlet.** The source is linked with the crate `moonlet-device` by its path: in the folder given with `--moonlet`, or else in the one that the tool was built from. If it is not there, that is an error. Moonlet is not on crates.io.
- **Not done:** other hardware than the CPU, overlapping of work, and optimisation beyond that of `rustc`.

## Comparing two systems

```text
moonlet compare <reference> <changed> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
```

It splits both system files, runs both [with one process per device](#running-device-programs) and the same inputs, and compares the returned values. The verifier cannot do this: it does not know what a program is meant to compute (4).

- **What must agree.** The inputs (names, with that of the program in front if it has one; axes in the same order; whole sizes, padding included; element types) and the returned values (the same, in the same order, but without the name of the program). If not, nothing is run. How values are split, how many devices there are, and all other values can differ.
- **Inputs.** `--inputs` is the same folder as for `moonlet run`. `--random` draws every cell between −1 and 1 and rounds it to the element type of the input, or draws whole numbers from −128 to 127 for `i32` and `i64`; the same seed gives the same inputs.
- **Random ids.** An input that is the `ids` of a `lookup` or an `update` gets numbers of rows instead: integers from 0 and below the number of rows of the table, without padding. For an `update` they all differ, if there are enough rows. It is found through `pad`, `trim`, `rename`, `unflatten`, `flatten`, `select`, `cut`, `convert`, `copy`, `all_gather`, `send` and `move`, in either of the two systems. With several tables the smallest one counts, so the last rows of the others are never read. If the input is computed with too, it has the same integers there. If the ids are computed from an input in another way, the input is drawn like any other, and the run stops at the first number that is not whole or not a row.
- **Tolerance.** With r = 10⁻¹⁰, or the number given, a cell may be off by **r × the largest absolute value in the result of the reference**. Another order of adding n products changes a sum by about √n · 10⁻¹⁶ of its size, so there is room for rounding and hardly any for mistakes. It is not a proof: a mistake with a smaller effect passes. If something is computed in a type with fewer digits, r is larger, by the type with the fewest in the two systems: 3·10⁻⁵ for `f32`, 0.8 % for `f16`, 3 % for `bf16`, which is 10⁻¹⁰ to the power of its digits ÷ 53. Instructions that only move, pick or negate numbers do not count: a `bf16` input that is only renamed, cut or converted to `f64` leaves r as it is. A result of whole numbers must be equal. Each returned value is compared by itself, with its own largest cell.
- **Answers.** `same`; `different`; `nothing proven`; `not compared`, if the systems do not fit together or one of them did not run. With several seeds or returned values, one `different` decides, and otherwise one `nothing proven`. The exit code is 0 only for `same`, 1 for the other three, and 2 for wrong usage or a file that cannot be opened.
- **Nothing proven** means that the results look equal and would also do so for many wrong programs: both have NaN or the same infinity in one place, every cell is 0, all cells (if there are several) have the same value, there are no cells, or more than one cell in 100 is off by more than r times its own size, and by more than 8 roundings of a cell of middle size, and passes only because another cell is much larger. A NaN or infinity on one side only is a difference.
- **Notes.** Said, but not a failure: an input in `--inputs` whose cells are all equal, and two files with the same text.
- **The first value that differs.** After `different`, both run once more and keep all values. Those with the same name (in programs of the same name), the same axes and the same sizes without padding are compared in the order of the reference. A partial sum is added up first. Not compared are values between the stages of a reduction, more generally every `+` value that communication made. A name can mean something else in the changed file, so this is a hint.
- **The last line is JSON**: `result`, `why` (text or null), `value` (the returned value that is furthest off), `largest_difference`, `at` (seed, cell, both numbers), `allowed`, `same_bits`, `hidden_cells` (cells that pass only because of larger ones), `first_different` (value, the instructions that make it, cell, both numbers) or null, `notes`, `tolerance`, `seeds`. For `not compared` there are only `result`, `why`, `tolerance` and `seeds`. NaN and infinity are strings.
- **Files** are in the folder for temporary files (`TMPDIR`) and are removed at the end, but not if the process is killed.

## Following a run

```text
moonlet follow <system file> <folder with logs> [--inputs <folder>]
```

[Checking your PyTorch code](pytorch.md) has an example. The command reads all files in the folder that end in `.log`, one from each rank of one run. Rank k is device k of the system, which must have no violations.

- **Answers.** `matches`, `different`, `looks equal` or `unclear`, and then what was found, with ranks and place. The exit code is 0 only for `matches`, 1 for the other three, and 2 for wrong usage or a file that cannot be opened.
- **`matches`** means that every rank computed its result as the system says, from the inputs that the program names, and that the ranks did the communication of the system and no other. Collectives in groups of one rank do not count. A `note` is no mistake.
- **`different`** is only said if it is known. If something before it was not understood, the result is computed with random inputs, as below, or the answer is `unclear`.
- **Random inputs.** A result that is not understood is computed for both sides with a few small sets of random inputs. If a cell differs, that is `different`: `cell [0, 3] of y is 0.25, and 0.5 in the system, for random inputs`. If all cells of all results are equal, the answer is `looks equal`. That is no proof, since a very small eps does not show, and so it does not pass in CI. What is not understood is named, and the communication may be another one. Large tensors are not computed, nor a run that read a number of an input with `.item()`. A log does not show `.tolist()`, so a program that decides something with it can be judged wrongly.
- **The number of exchanges** is compared if it is not known what they exchange: `all_reduce of 384 cells over the ranks [0, 1] is done 12 times, and 13 times in the system`. That is `different` if the rank sends fewer cells and fewer bytes in all than the system says. A program that joins two exchanges, or cuts one in two, sends as much, and the line is only the first reason of an `unclear`.
- **Padded axes.** The ranks can have pieces of several sizes, or pad them to one size. It is known whether the padding is 0, which a sum over it needs. A program that hides it does so with `masked_fill` and 0, or with the mask of an attention. A collective and a result can have the padding or leave it out.
- **Messages.** `dist.send`, `isend`, `recv`, `irecv` and `batch_isend_irecv` are compared with the `send` lines. They are paired in their order. If their tags are in another order, or a `recv` takes messages from any rank, the answer is `unclear`. A `send` of the system that nobody does, a message without a receiver, and a `recv` of another size are `different`. A message that the system does not have is named, and the answer is then not `matches`.
- **Order.** Ranks that begin two exchanges in different orders are `different`, even if this run went well: with some libraries they wait for each other for ever. With a `send`, only if each rank waits for its first one before it begins the second. If all ranks have the same order and the system has another one, that is a note.
- **`wait()`** is followed. A result that is used before it, and a tensor that is written before it, are `different`. If the program finds out in another way whether a collective is done, such as `is_completed()` or a future, the answer is `unclear`.

- **Single tensors.** `log.input("W", w, start=[2, 0])` says that `w` is the piece of the input `W` that begins at that cell, and `log.result(y)` that `y` is the result. [`matmul.py`](../examples/followed/matmul.py) is written like this. `log.call` and a module say both by themselves, without the start.
- **Pieces of the inputs.** `log.input("W", w)` without `start` leaves open which piece this is. It is taken for the one that the system gives this device, and `matches` then has the condition `if the inputs have the cells that the system says`, with a note that names these inputs. Two ranks that both have the first piece are not seen without `--inputs`. Without `start` and `axes`, the axes are found by their sizes: `nn.Linear` keeps a weight as {out, in}, and the system can have {in, out}. If two axes have the same number of cells, both ways fit, and the answer is `unclear` until `axes` names them. A shape that does not fit is `different`.
- **Names of the inputs.** `Log(folder, model)` takes the weights, the buffers and the arguments of `forward` for the inputs, and `log.call(f, …)` the arguments of a function. In a list or a dictionary they are `xs.0` and `batch.ids`, and arguments without a name `args.0`.
  - **Only what the run reads** is in the log, just before the line that reads it. A weight that nothing reads is not.
  - **`names={own: system}`** is for other names. `{layer}` in the own name is any number, and the system's name gets `@` and this number if it does not have it: `"layers.{layer}.up.weight": "layers_up"` is `layers_up@0` for layer 0. `"up[ffn, hidden]"` also says the axes of the tensor in its order, which two axes of one size need. A row that is about nothing is an error.
  - **A weight with several names** (tied) has the one that is in `names`, or else the first. If the system loads it as two inputs, the answer is `unclear`: one tensor cannot be both.
  - **Results** are the tensors that are returned, in their order, also those in lists and dictionaries. If the system returns fewer, compute what it returns in a function and use `log.call`.
  - **One log is one call.** A second one is an error, and a call of the module within itself or within `log.call` is a part of the first.
  - A name that only the run or only the system has makes the answer `unclear`, and both sides are listed.
- **Cells of the inputs.** Whether an input had the right cells is not in a log, and `matches` says so. `Log(folder, cells=True)` writes them too, as `rank<k>.<input>.npy`, when `log.input` is called, or when an input is first read. With `--inputs`, the same folder as for `moonlet run`, they are compared with the files of the whole inputs. They must be equal, also in the last digit. One that differs makes the answer `different`, and one that was not written makes it `unclear`.

`Log(folder)` in `moonlet.torch` writes `rank<k>.log`, a line for each thing that happens, and at once, so that a rank that hangs has a log too:

| Line | Meaning |
|---|---|
| `moonlet log 1`, `torch <version>`, `rank 0 of 2` | the head |
| `input x %0:float64[8,2]&0 at [0,2]` | this tensor is the piece of `x` that begins at this cell; without `at` it is not said which piece. `axes tok,hidden` if it has them in another order than the system |
| `aten::mm(self=%0, mat2=%1) -> %2:float64[8,16]&2 @ f.py:9` | an operation, its arguments and what it made; `!%2` is an argument that it writes to |
| `aten::lift_fresh(self=%3:float32[]&3, value=0.5) -> %3 @ f.py:9` | `torch.tensor(0.5)`. The number is written if the tensor has one cell and is on the CPU, also if the program took it from another tensor with `item()` |
| `begin 0 c10d::allreduce_(…) group 0 [0,1] reduce sum @ f.py:10` | a collective starts: its number, the name of the group, its ranks in order |
| `began 0 -> …`, `waited 0`, `asked 0 is_completed` | the call came back; `wait()` came back; the program asked in another way |
| `result %2 @ matmul.py:28` | what the system returns, and the line that says so. One line for each value, in the order of the system. The place can be missing: logs from before it was written are still read |
| `finished`, `stopped <error>` | the end; without it, the process was killed |

`%2` is a tensor. After it come its element type, its shape and the number of its memory, where they are new. **Not in the log:** operations of other threads, what a compiled function does inside, and what other libraries write to the memory of a tensor. After `numpy()` or `data_ptr()` during the log, nothing is assumed about that memory.

The log keeps no tensor alive, except those of a collective until `wait()`.

## Times

```text
moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]
```

**These are the times of this computer: its CPU and its loopback network, not those of the hardware that the topology describes.** They show where a program waits and what its parts cost here. They do not say which of two placements is faster on real chips and links.

- **Runs.** One process per device, [as in a run](#running-device-programs), runs its program once to warm up. Then it runs 10 times (or the number of `--repeat`) with a clock at both ends of every line, and as many times without, in turns. All devices start each run together, within the time of one small `all_reduce`.
- **Times** are the median, the quartiles and the extremes over these runs. Sums per device add up medians, so the parts need not give the whole exactly.
- **Waiting and moving.** In communication, a device waits until the last device that it needs has reached the instruction: all of the group in a collective, the sender in a receive. The rest of its time is moving data (and adding, in a reduction). Data that moves while somebody is still missing counts as waiting. A sender waits only if it was still sending when the last receiver came; a message that fits into the buffers on the way needs no receiver. `waits_for` is the device that came last most often, if there was waiting in at least half of the runs.
- **Reading files** is part of the run, since the `load` lines are, and is shown on its own. Another device can wait for it. Starting the processes, checking the programs and connecting is not part of the run and is given as one number.
- **What measuring costs** is shown in two ways: the time of whole runs with and without clocks at the lines, and the number of clock readings times the time of one. If the first difference is smaller than the spread, only the second one says something.
- **Memory.** The peak of the process (`VmHWM`, so only on Linux; it contains the program itself), and the most bytes that the values of the device need at once, counted from their shapes. Messages and copies within an instruction are only in the first.
- **The last line is JSON**: `warning`, `runs`, `whole_us`, `whole_without_clocks_us`, `clock_reading_us`, `start_us`, `longest` (the instruction that takes longest, without waiting and files), `devices` and `instructions`, one entry per device and line. All times are in microseconds. If it fails, there is no JSON and the exit code is 1.
- **Not done:** [executables](#executables) and other device programs (`--device-program`) are not timed.

Neither command changes what `moonlet run` does. Both start the devices with options that are only meant for them (`--values`; `--times` and `--repeat`).
