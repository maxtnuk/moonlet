# Tools reference

The options, files and exact behaviour of the tools. To learn how to use them, begin with [Getting started](getting-started.md) or [Checking your PyTorch code](pytorch.md).

**All of this is provisional.** It describes what the tools do today, and may change. Numbers in parentheses, such as (1.4), are sections of the [specification](../SPEC.md).

## All commands

| Command | Purpose |
|---|---|
| [`moonlet compile`](../crates/compiler/compile/README.md) | make an IR file from a model, a topology and a placement |
| [`moonlet check`](reading-the-ir.md#checking-a-file) | check IR files, models, topologies, placements, and folders of `split` |
| [`moonlet show`](reading-the-ir.md#what-each-device-does) | print what each device does, [why a line communicates](reading-the-ir.md#why-a-line-communicates), or what a model, topology or placement says |
| [`moonlet same`](comparing.md#does-it-compute-what-the-model-says) | check without running anything that an IR file computes what its model says; or [run two IR files](comparing.md#are-the-values-the-same) with the same inputs, and compare the results |
| [`moonlet follow`](pytorch.md) | compare the logs of a PyTorch program with an IR file |
| [`moonlet split`](running.md#one-program-per-device) | write one program per device |
| [`moonlet run`](running.md#running-the-programs) | run a system, one process per device, or one device alone; [`--times`](comparing.md#where-the-time-goes) measures how long each instruction takes, on this computer |
| [`moonlet build`](running.md#executables) | make an executable for each device |
| [`moonlet-cost`](../crates/compiler/cost/README.md) | print facts about each instruction (`--facts`), or estimated times (`--constants <file>`) |

`moonlet` lists its commands, and `moonlet <command> --help` prints the options of one. `moonlet-cost` is a program of its own: `cargo install --locked --path crates/compiler/cost`.

## Files

`moonlet check` and `moonlet show` see from the end of a name what a file is:

| | `moonlet check` | `moonlet show` |
|---|---|---|
| `.system.moonlet` | the rules of the specification, and that the text prints back unchanged | [what each device does](#showing-a-plan), or [why a line is there](#why-a-line-is-there) |
| a folder of `moonlet split` | that the programs fit together and make its system file; and that file | the same |
| [`.logical.moonlet`](../crates/frontend/logical/README.md) | names, axes and sizes | one computation in each line |
| [`.topo.moonlet`](../SPEC.md#12-the-system-file) | whether its lines fit together | its levels and binaries, and the text |
| [`.place.moonlet`](../crates/compiler/compile/README.md) | the three files together, but without compiling | how every axis is divided |

- **`moonlet show --text`** prints only the text in canonical form. For a folder, that is the system file which its programs make.
- **The last line of `moonlet check` is JSON**: `files`, `instrs`, `parse_errors`, `differ` (files that print back in another way), `violations` and `notes`. If there is a model, a placement or a folder, `mistakes` and `warnings` are there too.

## Showing a plan

```text
moonlet show <folder or system file> [--device <number>] [--width <columns>]
```

[Reading the IR](reading-the-ir.md#what-each-device-does) has examples. The tables are for people, and their layout may change.

- **Input.** A system file, or a folder of `moonlet split`. It is checked first. With a mistake, or a device that does not exist, the exit code is 1.
- **Shapes** are those of one device. `ffn:4(16)` is 4 of 16 cells, and `a:2(6▹8)` a piece of 6 cells padded to 8. With `..`, only an upper bound is known, and all bytes are the most that there can be.
- **Memory** is what is there while a line runs, its results included, as `moonlet check --memory` counts it (3.10). A shared memory has the bytes of all its devices. Without `memory` lines, `held` counts the values of the device.
- **Bytes.** `gives` and `gets` are the sizes of the values of one device before and after the line, not the traffic of an algorithm. [`moonlet-cost`](../crates/compiler/cost/README.md) estimates that.
- **All devices.** Devices with the same program share a column. Two rows without a common communication between them say nothing about which comes first.
- **Layers.** Lines that differ only in the number of the layer are shown once, with the bytes of the first round. A line below says if later rounds differ.
- **Loops over pieces** (1.7) are shown once, between two rules, with the bytes of round 0. *Another piece in every round of i* marks what `/i` cuts. The number of steps and `in all` count every round. If such a loop is repeated for every layer, each one is shown by itself.
- **Width.** 80 columns, or those of `--width`. Long names are cut, and shapes never.

## Why a line is there

```text
moonlet show <folder or system file> <instruction> [--place <placement>] [--width <columns>]
```

[Reading the IR](reading-the-ir.md#why-a-line-communicates) has an example. The instruction is written as in the file, `bus:ar1`. If that is not enough, more comes with it: the program, `train/nvswitch:ar1`; the round of a loop over layers, `nvswitch:ar1@3`; or the loop over pieces, `lp2/nvswitch:ar1`.

- **Where the answer is from.** Only the types, the rules of the instructions, and which line reads which value. No instruction is known by its name.
- **state.** `+core`: each core has a part of a sum. `tok:8/board`: each board has a piece of the axis. For `send`: which devices have the value.
- **made by.** The lines that sum over a split axis, those that keep it, and those where it was split.
- **needed by.** The lines that need the complete sum or the whole axis, and the result. A reader that needs less is named too. That a returned value is whole is a fact about the file and not a rule.
- **Loops over pieces** (1.7). *state* names the pieces of a device and those of a round, and only the first can be a reason to communicate.
- **begins at,** only with `--place`: the line of the placement that asked for the split. If the placement does not divide that input like this, the answer is `no line`. If the placement divides any input in another way than the file, or if it cannot be told whether the models agree, there is a warning. Another model or other devices are refused.
- **For `send` and `move`,** only the lines next to them are named. The line `ffn → (chip·node)`, which only numbers the pieces, is not mentioned.
- **Refused,** with the reason and exit code 1: a file with violations, `broadcast`, `scatter`, and lines that do not communicate.

## Device programs

`moonlet split` writes a folder. Its files are generated, and nobody edits them:

| File | Content |
|---|---|
| `system.moonlet` | a copy of the system IR, byte for byte. If it has [loops over layers](../crates/compiler/compile/README.md#loops), they are written out |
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

- **Fingerprint.** The 64-bit FNV-1a hash of `system.moonlet`. It notices files that were mixed by accident, and gives no security.
- **Device number.** Its digits are the coordinates, outermost level first. With `levels node × 2, chip × 4`, device 6 is chip 2 of node 1.
- **Memories.** The `memory` lines are those of the topology. The devices share a memory of a larger group equally: with `levels core × 4`, each may use 4 GiB of `memory dram of chip  dram size=16GiB`.
- **Which device has which line.** Compute and collective instructions are on the devices that hold the result: all, unless the type names owners (`@node:0`). `send` is on the devices at `from`, and `recv`, with the same instruction name, on those at `to`. `return` is on the devices that hold the value.
- **Lines are those of the system,** so a device finds its piece, its group and its peer from the line, the levels and its own coordinates. A group are the devices that differ only in the digits that are reduced or gathered, in the order of their numbers. `order=` counts in that order. A device that a stage does not list keeps its value.
- **Named programs** (1.4). Instead of `levels` and `split` lines there is `section <name>`, and one line for each program of the system: `devices train on chip 0 1  levels chip × 2`. `run.plan` has the kind of each device (`device 2 cpu cpu:0 runs p1`). A `move` is in the programs of the receivers, and with the name of its program in front in that of the sender.
- **`after`** is unchanged. It can name an instruction that the device does not have, and the device does not wait for that.
- **Order.** The lines of every program are in the order of the system (1.2), so blocking communication cannot deadlock. A runtime that overlaps work must keep the order of communication in some other way.

`moonlet check`, `show` and `run` accept a folder only if fingerprints, levels and definitions agree, every device has the lines and values that the system says, and the programs together give `system.moonlet` byte for byte.

`moonlet split` refuses a system that breaks a rule or is outside the core form (1.1), levels whose groups differ in size, stages over only a part of a level, and an instruction of your own (1.5) that gathers over several digits in an order other than that of the `split` line and has no `order=`.

## Running device programs

```text
moonlet run <system file or folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
moonlet run <system file or folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
moonlet run <system file or folder> --inputs <folder> --results <folder> --device <number> --replay <recording>
```

The first form starts one process per device, with the second form or as [executables](#executables), and puts the result together. The second form is one device of a joint run. The third is one device alone. [Times](#times) has a fourth.

- **A system file** is split as `moonlet split` does it, into a folder in `TMPDIR` that is removed at the end. If the command is killed, the folder stays.
- **Execution.** A device executes its lines one after the other, and drops a value after its last use. Before that, it checks the folder, the shapes of the inputs, and whether the backend has every instruction. `switch_reduce` is not supported: no process stands for a switch.
- **Upper bounds** (`tok:..4096`, 1.6). Every device reads the size from the heads of the input files. An empty input, one above the bound, and two that differ are errors. Devices that found different sizes do not start together.
- **Element types.** All types of (3.8) are computed in `f64`, and each result is rounded once to its type. Devices send the bytes of the type.
- **Inputs.** `<value>.npy` for every `load` line: the whole value, little-endian, C order, as `<f2`, `<f4`, `<f8`, `<i4` or `<i8`. If the program pads the value next, the file can have this padding already, with 0 in the added cells, as a result does. The name is that of the line, also for a layer: `layers_up@0.npy`. A number that the element type does not have is an error, because only `convert` rounds. The inputs of a named program are in a folder with its name: `prep/raw.npy`.
- **Results.** Device k writes its piece to `<value>.device<k>.npy`, and the first form also `<value>.npy`, the whole value with its padding. `bf16` is written as `<f4`. Copies of the same piece must have the same bits.
- **Device programs.** `--device-program cpu=<file>` starts that file for every device of the kind `cpu`, with the arguments of the second form. A name without `/` is looked up in `PATH`. All other kinds run on the CPU backend, or with `--built` as their executables. A program made with `moonlet_device::interpret` takes the first form too, and is then every device.
- **Meeting.** Device 0 listens at the address; port 0 means any free one, which it prints. All compare the fingerprint and the number of devices. A difference, a device that appears twice, and one that does not appear in time are errors on all devices.
- **Only loopback addresses are accepted,** because the connections are neither authenticated nor encrypted.
- **Sums.** The first device of the group makes the sum in the order that the line says, and `order=any` is `((x₀ + x₁) + x₂) + …`. So all devices get the same bits. The last digits can differ from the undivided computation.
- **Failures.** A device that fails tells the others why. If a process dies, whoever waits for it stops with an error that names it. A device that hangs without ending is not noticed.
- **No process stays behind.** Devices that do not stop by themselves are ended after two seconds. If the first form is killed, its devices end too: it sets `MOONLET_STOP_ON_EOF`, and with this variable a device ends when its standard input does.
- **Recording.** `--record` writes `device<k>/<binary>.<id>.npy` for every value that a device received (in a loop with the round, `noc.lp1_0_ar1.npy`), and `device<k>/recording.txt`. `--replay` takes the values from there, and gives the same bits if the inputs are the same. The recording does not contain the inputs, so it does not notice other ones.
- **Memories** (3.10). The CPU backend puts all values into ordinary memory, and a line on the standard error says so.

## Executables

```text
moonlet build <system file or folder> -o <new folder> [--moonlet <folder>]
<executable> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>] [--source <fingerprint>]
<executable> --inputs <folder> --results <folder> --device <number> --replay <recording> [--source <fingerprint>]
```

An executable is a [device](#running-device-programs): inputs, results, failures and recordings are the same, and so are the bits. Built and interpreted devices can take part in one run. [Running](running.md#executables) has an example.

- **What is written.** An executable for every `<name>.prog`, and `rust-source`, a cargo package with one source file per program. Instructions that cannot be built, such as a [loop over pieces or with a value for each token](running.md#loops-over-pieces-and-tokens), are listed, and then nothing is written. If cargo fails, `rust-source` stays, to be looked at.
- **The source.** Each instruction is preceded by its line, and computation is written as loops. What depends on the device is a `match` over the devices that run the program.
- **Named programs** (1.4). The programs of all kinds of devices are built, also of a kind that gets a `--device-program` later.
- **Upper bounds** (1.6). The size is found when the executable starts, as in `moonlet run`. An instruction that somebody else adds with `moonlet_codegen::Emitters` cannot have such an axis.
- **What it checks.** An executable refuses a device number that does not run its program, and with `--source` another fingerprint than its own. It does not read the folder of the programs.
- **Finding Moonlet.** The source is linked with the crate `moonlet-device`, in the folder of `--moonlet` or else in the one that the tool was built from.

## Comparing two systems

```text
moonlet same <reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
```

It runs both with the same inputs, and compares the returned values. [Comparing](comparing.md#are-the-values-the-same) has examples.

- **What must agree.** The inputs (names, axes in the same order, whole sizes, element types) and the names of the returned values. If not, nothing is run. How values are split, and how many devices there are, can differ.
- **Random inputs.** Cells between −1 and 1, or whole numbers from −128 to 127 for `i32` and `i64`. The same seed gives the same inputs.
- **Random ids.** An input that is the `ids` of a `lookup` or an `update` gets numbers of rows. This also works if it is only moved, cut or converted before that. If the ids are computed in another way, the run stops at the first number that is no row.
- **Tolerance.** A cell may be off by **r × the largest cell of the result of the reference**. r is 10⁻¹⁰, or the number given. If something is computed in a type with fewer digits, it is larger: 3·10⁻⁵ for `f32`, 0.8 % for `f16`, 3 % for `bf16`. Results of whole numbers must be equal. This leaves room for rounding, and is no proof: a mistake with a smaller effect passes.
- **Answers.** `looks equal`, `different`, `nothing proven`, or `not compared` if the systems do not fit together or one did not run. The exit code is 0 only for `looks equal`, 1 for the others, and 2 for wrong usage or a file that cannot be opened.
- **Nothing proven** means that many wrong programs would look equal too: NaN or the same infinity on both sides, all cells 0 or all the same, no cells, or more than one cell in 100 that passes only because another one is much larger.
- **The first value that differs.** After `different`, both run again, and values with the same name, axes and sizes are compared in the order of the reference. A name can mean something else in the changed file, so this is a hint.
- **The last line is JSON**: `result`, `why`, `value` (the returned value that is furthest off), `largest_difference`, `at` (seed, cell, both numbers), `allowed`, `same_bits`, `hidden_cells` (cells that pass only because of larger ones), `first_different`, `notes`, `tolerance`, `seeds`. For `not compared` there are only `result`, `why`, `tolerance` and `seeds`. NaN and infinity are strings.
- **Files** are in the folder for temporary files (`TMPDIR`), and are removed at the end.

## Following a run

```text
moonlet follow <system file> <folder with logs> [--inputs <folder>]
```

[Checking your PyTorch code](pytorch.md) has an example. The command reads all files in the folder that end in `.log`, one from each rank of one run. Rank k is device k of the system.

### The answer

- **Exit code.** 0 for `matches`, 1 for `matches` with a condition, `different`, `looks equal` and `unclear`, and 2 for wrong usage or a file that cannot be opened.
- **`matches`** means that every rank computed its result as the system says, and that the ranks did the communication of the system and no other. An exchange can be of another kind if every rank gets the same from it, such as an `all_gather` and a sum for an `all_reduce`. A note then says which one, and how many bytes more or less that is ([more](../crates/compiler/follow/README.md#an-exchange-of-another-kind)). Collectives in groups of one rank do not count. A `note` is no mistake.
- **The condition,** `if the inputs have the cells that …`, is there until the cells are compared: the log alone does not show whether a piece is the right one. If the run does not say which piece a rank has, it is taken for that of the system, and a note names these inputs. Two ranks that both have the first piece are seen only with `--inputs`.
- **`different`** is only said if it is known.
- **`looks equal`** means that something was not understood, and that the results have the same cells for a few sets of small random inputs. That is no proof: a very small eps does not show. Large tensors are not computed, nor a run that reads a number of an input with `.item()`. A log does not show `.tolist()`, so a program that decides something with it can be judged wrongly.
- **The number of exchanges** is compared if it is not known what they exchange. If a rank sends fewer cells and fewer bytes than the system says, the answer is `different`.
- **Order of sums.** A log does not say in which order a library adds. If the system promises one, there is a note.

### What it looks at

- **Padded axes.** The ranks can have pieces of several sizes, or pad them to one size. A sum over the padding needs it to be 0.
- **Messages.** `dist.send`, `isend`, `recv`, `irecv` and `batch_isend_irecv` are paired in their order, and compared with the `send` lines. If their tags are in another order, or a `recv` takes messages from any rank, the answer is `unclear`. A `send` of the system that nobody does, a message without a receiver, and a `recv` of another size are `different`. A message that the system does not have is named, and the answer is then not `matches`.
- **Order.** Ranks that begin two exchanges in different orders are `different`, even if this run went well: with some libraries they wait for each other for ever. If all ranks have the same order and the system has another one, that is a note.
- **`wait()`.** A result that is used before it, and a tensor that is written before it, are `different`. If the program finds out in another way whether a collective is done, such as with `is_completed()`, the answer is `unclear`.

### Inputs and results

`Log(folder, model)` takes the weights, the buffers and the arguments of `forward` for the inputs, and what is returned for the results. `log.call(f, …)` does the same for a function. In a list or a dictionary the names are `xs.0` and `batch.ids`, and arguments without a name are `args.0`.

- **Only what the run reads** is in the log.
- **`names={own: system}`** is for other names. `{layer}` is any number: `"layers.{layer}.up.weight": "layers_up"` is `layers_up@0` for layer 0. A name that only one side has makes the answer `unclear`, and both sides are listed.
- **Axes** are found by their sizes, so a weight can be {out, in} or {in, out}. If two axes have the same size, the answer is `unclear` until you name them: `"up[ffn, hidden]"`. If two axes are one dimension of the tensor, `·` or `*` stands between them, the one that counts most first: `"q[heads·hd, hidden]"`.
- **A weight with several names** (tied) has the one that is in `names`, or else the first. If the system loads it as two inputs, the answer is `unclear`.
- **Results** are the returned tensors, in their order. If the system returns fewer, compute what it returns in a function, and use `log.call`.
- **One log is one call.** A second one is an error.
- **Single tensors.** `log.input("W", w, start=[2, 0])` says that `w` is the piece of the input `W` that begins at that cell. `start` and `axes=[…]` can be left out. `log.result(y)` says that `y` is the result. [`matmul.py`](../examples/followed/matmul.py) is written like this.
- **Cells.** `Log(folder, cells=True)` also writes the cells of each input, as `rank<k>.<input>.npy`. With `--inputs`, the same folder as for `moonlet run`, they are compared with the whole inputs. They must be equal, also in the last digit. One that was not written makes the answer `unclear`.

### The log

Each rank writes `rank<k>.log`, a line for each thing that happens, and at once, so that a rank that hangs has a log too:

| Line | Meaning |
|---|---|
| `moonlet log 1`, `torch <version>`, `rank 0 of 2` | the head |
| `input x %0:float64[8,2]&0 at [0,2]` | this tensor is the piece of `x` that begins at this cell. `at` and `axes tok,hidden` can be missing. After `at`, `of [16,4]` is the shape of the whole tensor, if PyTorch divided it (`DTensor`) |
| `aten::mm(self=%0, mat2=%1) -> %2:float64[8,16]&2 @ f.py:9` | an operation, its arguments and what it made; `!%2` is an argument that it writes to |
| `aten::lift_fresh(self=%3:float32[]&3, value=0.5) -> %3 @ f.py:9` | `torch.tensor(0.5)`. The number is written if the tensor has one cell and is on the CPU |
| `begin 0 c10d::allreduce_(…) group 0 [0,1] reduce sum @ f.py:10` | a collective starts: its number, the name of the group, its ranks in order. ` strides %2=[6,1]` before the `@` is for tensors that are not contiguous |
| `began 0 -> …`, `waited 0`, `asked 0 is_completed` | the call came back; `wait()` came back; the program asked in another way |
| `result %2 @ matmul.py:28` | what the system returns, and the line that says so |
| `finished`, `stopped <error>` | the end; without it, the process was killed |

`%2` is a tensor. After it come its element type, its shape and the number of its memory, where they are new. The log keeps no tensor alive, except those of a collective until `wait()`.

**Not in the log:** operations of other threads, what a compiled function does inside, and what other libraries write to the memory of a tensor. After `numpy()` or `data_ptr()` during the log, nothing is assumed about that memory.

## Times

```text
moonlet run <system file or folder> --times (--inputs <folder> | --random <seed>) [--repeat <number>] [--results <new folder>]
```

**These are the times of this computer: its CPU and its loopback network, not those of the hardware that the topology describes.** They do not say which of two placements is faster on real chips and links.

- **Runs.** The program runs once to warm up. Then it runs 10 times (or the number of `--repeat`) with a clock at both ends of every line, and as many times without, in turns.
- **Times** are the median, the quartiles and the extremes. Sums per device add up medians, so the parts need not give the whole exactly.
- **Waiting and moving.** In communication, a device waits until the last device that it needs has reached the instruction. The rest of its time is moving data, and adding. `waits_for` is the device that came last most often, if there was waiting in at least half of the runs.
- **Reading files** is part of the run, and is shown on its own. Starting the processes, checking the programs and connecting are not, and are given as one number.
- **What measuring costs** is shown in two ways: whole runs with and without clocks, and the number of clock readings times the time of one.
- **Memory.** The peak of the process (only on Linux; it contains the program itself), and the most bytes that the values of the device need at once.
- **The last line is JSON**: `warning`, `runs`, `whole_us`, `whole_without_clocks_us`, `clock_reading_us`, `start_us`, `longest`, `devices` and `instructions`. All times are in microseconds. If it fails, there is no JSON and the exit code is 1.
- **Not done:** [executables](#executables) and other device programs are not timed.
