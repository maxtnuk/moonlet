# moonlet split: a program for each device

> **Provisional:** the format of these files [may change or go away](../../SPEC-PROVISIONAL.md#7-files-that-tools-write).

`moonlet split` writes one program for each device, to take a plan to another runtime:

```console
$ moonlet split examples/matmul-2-chips.system.moonlet -o parts
parts: devices.txt p0.prog system.moonlet
```

Both chips do the same, so they share `p0`. In a pipeline there are several programs. This is `parts/p0.prog`:

<!-- run: cat parts/p0.prog -->
```console
moonlet device program (provisional)
source fnv1a64:07bca1330a6790a1
levels chip × 2

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
```

and `parts/devices.txt`:

<!-- run: cat parts/devices.txt -->
```console
moonlet devices (provisional)
source fnv1a64:07bca1330a6790a1
device 0 chip:0 runs p0
device 1 chip:1 runs p0
```

`moonlet show --text` is the way back. It does not trust the folder: it checks every file against `system.moonlet` and prints the text put together from the programs.

```console
$ moonlet show --text parts | cmp - examples/matmul-2-chips.system.moonlet && echo same
same
```

`moonlet run`, `build`, `check` and `show` take such a folder in the place of the plan. If you give them the plan, `run` and `build` split it by themselves into a temporary folder, so you need this only to look at the programs.

## Options

```console
$ moonlet split --help
moonlet split: one program for each device

usage:
  moonlet split <plan> [-o <new folder>]

  -o <new folder>  where the programs go, with a copy of the plan, and devices.txt, which says which device runs which

Devices that do the same share one program.
Without -o, the folder is output/<name of the plan>.parts next to the plan. It is replaced when it is made again, but not if somebody changed it.
```

## The folder

The files are generated, and nobody edits them:

| File | Content |
|---|---|
| `system.moonlet` | a copy of the plan, byte for byte. If it has [loops over layers](../placements/loops.md), they are written out |
| `<name>.prog` | a device program. Devices that do the same share one file |
| `devices.txt` | which device runs which program |

`moonlet check`, `show` and `run` accept a folder only if fingerprints, levels and definitions agree, every device has the lines and values that the plan says, and the programs together give `system.moonlet` byte for byte.

Some plans are [refused](../limits/compiler.md#moonlet-split).

## Details

The numbers in this grammar are sections of the [specification](../../SPEC.md), and *P1* is chapter 1 of [SPEC-PROVISIONAL](../../SPEC-PROVISIONAL.md):

```text
program file = "moonlet device program (provisional)" newline
               "source " fingerprint newline
               "levels " level " × " number (", " level " × " number)* newline      all levels, outermost first
               (memory line newline)*                                               those of the topology, as in P5
               (split line newline)*                                                as in P1
               ("op " definition newline)*                                          those of the plan (P3)
               newline "program" newline ("  " step newline)* ["  return " value (", " value)* newline]
step         = program line of 1.2; in a send, "recv" replaces "send" on the devices that receive
devices.txt  = "moonlet devices (provisional)" newline "source " fingerprint newline (device newline)+
device       = "device " number [" " kind] (" " level ":" number)+ " runs " name    every device once, in the order of their numbers;
                                                                                    the kind if the programs of the plan have names
fingerprint  = "fnv1a64:" 16 hexadecimal digits, lower case
```

- **Fingerprint.** The 64-bit FNV-1a hash of `system.moonlet`. It notices files that were mixed by accident, and gives no security.
- **Device number.** Its digits are the coordinates, outermost level first. With `levels node × 2, chip × 4`, device 6 is chip 2 of node 1.
- **Memories.** The `memory` lines are those of the topology. The devices share a memory of a larger group equally: with `levels core × 4`, each may use 4 GiB of `memory dram of chip  dram size=16GiB`.
- **Which device has which line.** Compute and collective instructions are on the devices that hold the result: all, unless the type names owners (`@node:0`). `send` is on the devices at `from`, and `recv`, with the same instruction name, on those at `to`. `return` is on the devices that hold the value.
- **Lines are those of the plan,** so a device finds its piece, its group and its peer from the line, the levels and its own coordinates. A group are the devices that differ only in the digits that are reduced or gathered, in the order of their numbers. `order=` counts in that order. A device that a stage does not list keeps its value.
- **Named programs** ([SPEC-PROVISIONAL 2](../../SPEC-PROVISIONAL.md#2-several-programs-in-one-file)). Instead of `levels` and `split` lines there is `section <name>`, and one line for each program of the plan: `devices train on chip 0 1  levels chip × 2`. `devices.txt` has the kind of each device (`device 2 cpu cpu:0 runs p1`). A `move` is in the programs of the receivers, and with the name of its program in front in that of the sender.
- **`after`** is unchanged. It can name an instruction that the device does not have, and the device does not wait for that.
- **Order.** `devices.txt` says nothing about it: all devices start together. A line waits for those in its `after(…)`, and the lines of every program stand in one order that does so, that of the plan ([SPEC 1.2](../../SPEC.md#12-the-system-file)), so blocking communication cannot deadlock. A runtime that overlaps work must keep the order of communication in some other way.
