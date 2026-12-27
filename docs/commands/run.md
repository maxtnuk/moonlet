# moonlet run: run a plan

`moonlet run` runs a plan on this computer, with one process for each device:

```console
$ moonlet run examples/matmul-2-chips.system.moonlet --inputs examples/matmul-2-chips.inputs --results out
2 devices, one process each: 3178397 3178400
y : {tok:8, ffn:16} f64 ^ → out/y.npy
$ ls out
y.device0.npy
y.device1.npy
y.npy
```

[Run a plan](../running.md) explains it.

## Options

```console
$ moonlet run --help
moonlet run: a plan on this computer, with one process for each device; with --times, how long each line takes

usage:
  moonlet run <plan or folder> --inputs <folder> --results <new folder> [--overlap] [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
  moonlet run <plan or folder> --times (--inputs <folder> | --random <seed>) [--overlap] [--repeat <number>] [--results <new folder>] [--json]
  moonlet run <plan or folder> --inputs <folder> --results <folder> --device <number> --join <address> [--overlap] [--record <folder>] [--timeout <seconds>]
  moonlet run <plan or folder> --inputs <folder> --results <folder> --device <number> --replay <recording> [--overlap]

  --inputs <folder>               the whole inputs, as .npy files
  --results <new folder>          where the results go
  --overlap                       every device computes while it communicates, in the order that the plan has for each binary
  --built <folder>                the devices are the executables of moonlet build
  --device-program <kind>=<file>  another program for the devices of one kind
  --record <new folder>           also writes what every device received
  --timeout <seconds>             how long the devices may take to meet, 30 if this is left out
  --times                         how long every line takes on every device
  --random <seed>                 random inputs, for --times
  --repeat <number>               so many runs for --times, 10 if this is left out
  --json                          for --times: the answer as JSON on standard output, and the text for people on standard error
  --device <number>               be only this device
  --join <address>                where device 0 listens
  --replay <recording>            take what the others send from a recording of moonlet run

A folder is one that moonlet split wrote. A plan is split into a temporary folder.
Without --device it starts all devices, and puts the results together.
```

The first form starts one process per device, with the third form or as [executables](build.md), and puts the result together. The second one [measures times](../running/times.md). The third is one device of a joint run, and the last is one device alone.

## Files

- **Inputs.** `<value>.npy` for every `load` line: the whole value, as `<f2`, `<f4`, `<f8`, `<i4` or `<i8`. If the program pads the value, the file can have this padding already, with 0 in the added cells, as a result does. The name is that of the line, also for a layer: `layers_up@0.npy`. `load w[layer:4=0, h]` reads one layer of `w.npy`, which has all four. A number that the element type does not have is an error, because only `convert` rounds. The inputs of a named program are in a folder with its name: `prep/raw.npy`.
- **Results.** Device k writes its piece to `<value>.device<k>.npy`, and the first form also `<value>.npy`, the whole value with its padding. `bf16` is written as `<f4`. Copies of the same piece must have the same bits.
- **Upper bounds** (`tok:..4096`, [SPEC 1.3](../../SPEC.md#13-sizes-that-are-known-when-the-program-starts)). Every device reads the size from the heads of the input files. An empty input, one above the bound, and two that differ are errors. Devices that found different sizes do not start together.

[Start the devices one by one](../running/devices.md) says how the devices meet, what happens if one fails, and what a recording of `moonlet run` has.

## Details

- **A plan** is split as `moonlet split` does it, into a folder in `TMPDIR` that is removed at the end. If the command is killed, the folder stays.
- **Execution.** Without `--overlap`, a device executes its lines one after the other, and drops a value after its last use. Before that, it checks the folder, the shapes of the inputs, and whether the backend has every instruction. [What cannot run](../limits/running.md).
- **Element types.** All types of [SPEC 3.7](../../SPEC.md#37-element-types) are computed in `f64`, and each result is rounded once to its type. Devices send the bytes of the type.
- **Sums.** The first device of the group makes the sum in the order that the line says, and `order=any` is `((x₀ + x₁) + x₂) + …`. So all devices get the same bits. The last digits can differ from the undivided computation.
- **Device programs.** `--device-program cpu=<file>` starts that file for every device of the kind `cpu`, with the arguments of the third form. A name without `/` is looked up in `PATH`. All other kinds run on the CPU backend, or with `--built` as their executables. A program made with `moonlet_device::interpret` takes the first form too, and is then every device.
- **Memories** ([SPEC-PROVISIONAL 5](../../SPEC-PROVISIONAL.md#5-memory)). The CPU backend puts all values into ordinary memory, and a line on the standard error says so.
- **Byte order.** The numbers in the files are little-endian and in C order.

## With `--overlap`

A device computes while it communicates. Its lines are in queues: one for all that it loads and computes, and one for the communication of each binary, such as `nvswitch` and `ib`.

- **A line begins** when the one before it in its queue has ended, and those that it needs. Each queue keeps the order of the plan.
- **A loop with communication** has the queues of all its lines for itself. Its rounds overlap if it has `ahead=`.
- **The results** are the same, bit by bit.
- **Values stay longer,** so the device [counts](../plan/memory.md#lines-that-overlap) before it starts whether they fit.
