# Reading the IR

What an IR file says, line by line, and how to check it. `moonlet compile` writes such files. You can also write or change them by hand. The exact rules are in the [specification](../SPEC.md).

## A small file

`y = x · W`, a matrix product that sums over the axis `hidden`, which is divided over two chips:

```console
$ cat examples/matmul-2-chips.system.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
```

| Line | Meaning |
|---|---|
| `level chip device` | The things that compute are called `chip`. |
| `level node = chip × 2  nvswitch bw=900` | A node has two chips, joined by `nvswitch` links of 900 GB/s in each direction. |
| `chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64` | Every chip reads its own piece of `x` from outside. `x` has 8 × 4 cells in total. `/chip` means that `hidden` is split over the chips, so each chip holds 8 × 2 cells. |
| `chip:ld2: load W …` | The same for `W`: each chip holds 2 of the 4 rows. |
| `chip:m1: matmul … contract=hidden → y.p : {…} +chip` | Every chip multiplies its pieces and sums over the part of `hidden` that it has. The result has the full shape, but it is only a part of the sum. `+chip` says so: adding over the chips gives the real value. `after(…)` says that both loads must have finished. |
| `nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {…} ^` | The nvswitch links add the parts of the two chips. `^` means that every chip now has the same whole value. |
| `return y` | The result of the program. There can be several: `return y, z`. |

## The parts of a line

```text
chip   :  m1  :  matmul x[…], W[…] contract=hidden  →  y.p  :  {tok:8, ffn:16} f64 +chip   after(chip:ld1, chip:ld2)
binary    id     instruction                           name    type: sizes, and state  what it waits for
```

- **Binary**: the part of the machine that does it. This is the device that computes (`chip`) or a kind of link (`nvswitch`, `ib`). The names come from the topology and [can be any](getting-started.md#the-names-are-yours).
- **Instruction**: what is done, with the names of its operands and with settings such as `contract=hidden`. A setting can be a number: `rmsnorm x[tok, hidden] over=hidden eps=1e-5` adds 10⁻⁵ to the mean, so that a line of zeros is not divided by 0.
- **Sizes** are those of the whole value, not of the piece on one device.
- **Element type**: how a cell is stored, here `f64`. It is always written, and only the instruction `convert` changes it ([SPEC 3.8](../SPEC.md#38-element-types)).
- **`after`** is the only thing that orders the program. The order of the lines has no meaning. A line that reads a value must wait, directly or through others, for the line that makes it.

## States

The type of a value says what each device has of it. There are four marks:

| Mark | What a chip has | How it becomes whole |
|---|---|---|
| `hidden:4/chip` | its own piece of the axis | put the pieces together: `all_gather` |
| `+chip` | a partial sum: all cells, but each is only a part of the sum | add over the chips: `all_reduce` |
| `^` | the whole value, the same on every chip | it is whole |
| `@node:0` | something only if it is in node 0 | move it to others: `send` |

- With several levels, a value can have a mark for each: `{tok:8/node, ffn:16} f64 +chip` is divided over the nodes, and within a node it is a partial sum.
- `^chip` is a copy on every chip of a node. A single `^` means every device.
- `hidden:4/(node·chip)` divides one axis over both levels. The first one counts most: node 0 has the first half.
- `ffn:16▹18` is an axis with 16 entries, padded with zeros to 18 so that it can be divided by 3.
- `tok:..4096` is an axis with at most 4096 entries. The size is found in the inputs when the program starts. `tok:..4096▹×8` is the same axis, padded with zeros to a multiple of 8 ([SPEC 1.6](../SPEC.md#16-sizes-that-are-known-when-the-program-starts)).

The marks follow from the instruction and its inputs. [SPEC 3.3](../SPEC.md#33-compute-instructions-input-state--output-state) has the table, and also what every instruction computes.

## Checking a file

`moonlet check` reads a file, checks that it prints back unchanged, and applies all rules of the specification:

```console
$ moonlet check examples/matmul-2-chips.system.moonlet
examples/matmul-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

In [`matmul-2-chips-broken.system.moonlet`](../examples/matmul-2-chips-broken.system.moonlet), the `matmul` claims that its result is already whole (`^` instead of `+chip`):

```console
$ moonlet check examples/matmul-2-chips-broken.system.moonlet
examples/matmul-2-chips-broken.system.moonlet: 4 instructions, 2 violations, 0 notes
  violation OP2  chip:m1 (line 8): matmul: the output must be {tok:8, ffn:16} f64 +chip, found {tok:8, ffn:16} f64 ^
  violation AR1  nvswitch:ar1 (line 9): the input must have +chip, the partial sum to reduce: {tok:8, ffn:16} f64
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 2, "rules": {"OP2": 1, "AR1": 1}}, "notes": {"n": 0, "rules": {}}}
```

- `OP2` and `AR1` are names of rules in the [specification](../SPEC.md#3-rules).
- *Notes* are points on which the specification is undecided.
- The exit code is 0 without violations, 1 with violations or text that cannot be read, and 2 for wrong usage.

### The memory of a device

A topology can also say which memories a device has. A value is then in one of them: `in scratch` at the end of its type, or nothing for the default memory. In [`matmul-4-cores.system.moonlet`](../examples/matmul-4-cores.system.moonlet), four cores share a `dram`, each has a small `scratch`, and they multiply only what is there:

```text
  memory dram of chip  dram size=16GiB
  memory scratch of core  scratchpad size=512KiB  from dram bw=32
  compute matmul, mul, add in scratch
```

So `copy` lines bring the values there and back. With `--memory`, `moonlet check` also says how much of each memory is used, in which line most of it, and by what:

```console
$ moonlet check --memory examples/matmul-4-cores.system.moonlet
examples/matmul-4-cores.system.moonlet: 7 instructions, 0 violations, 0 notes
  memory dram: 1179648 of 17179869184 bytes at core:ld2 (line 10): W 4 × 262144, x 4 × 32768
  memory scratch: 425984 of 524288 bytes at core:m1 (line 13): W.s 262144, product.s 131072, x.s 32768
{"files": 1, "instrs": 7, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

If it is more than the memory has, that is a violation (ME4). [SPEC 3.10](../SPEC.md#310-memory-provisional) says what is counted. The CPU can run such a file, but only [imitates the memories](running.md#other-memories).

All values together can fit although one device has more than its part, which is the size divided by the number of devices that share the memory. That is no violation, but a device that [keeps to its part](extending.md#a-backend-with-memory-of-its-own) can stop there. It may not, if it puts the result in the place of an operand. So `--memory` notes it, for the device that needs most of each memory:

```text
note ME4  core:cp3 (line 14): this line needs 2080 bytes of dram on device 1 (chip:0 core:1), but each of the 4 devices that share it has a part of 2 KiB: x 1040 bytes, y 1040 bytes; all values together fit
```

### Piece by piece

A value can be too large for a small memory. A loop then goes through its pieces. [`matmul-4-cores-rounds.system.moonlet`](../examples/matmul-4-cores-rounds.system.moonlet) multiplies an `x` that is four times as long, with the same `scratch`:

```text
  core:lp1: loop i:4 → product.p : {tok:256, o:512} f32 +core  after(core:ld1, core:cp1)
    core:cp2: copy x[tok/i, h/core] → x.s : {tok:256/i, h:512/core} f32 in scratch
    core:m1: matmul x.s[tok/i, h/core], W.s[h/core, o] contract=h → product.s : {tok:256/i, o:512} f32 +core in scratch  after(core:cp2)
    core:cp3: copy product.s[tok/i, o] → product.i : {tok:256/i, o:512} f32 +core  after(core:m1)
    yield product.i
```

- **`loop i:4`** does the indented lines four times. In them, `/i` reads like `/core`: `tok:256/i` is the piece of round i, which has 64 cells.
- **`yield product.i`** gives the piece to the loop, which puts the four together. So `product.p` has all of `tok`, without `/i`.
- **A sum** works in the same way. If the rounds cut `h`, over which the product sums, each one makes only a part of the sum. The mark is `+i`, and the loop adds the parts.
- **`carry s=first`** after `loop i:4` hands a value from each round to the next.

The memory that a core needs is the same as before, 425984 bytes:

```console
$ moonlet check --memory examples/matmul-4-cores-rounds.system.moonlet
examples/matmul-4-cores-rounds.system.moonlet: 8 instructions, 0 violations, 0 notes
  memory dram: 4194304 of 17179869184 bytes at noc:ar1 (line 17): product.p 4 × 524288, product 4 × 524288
  memory scratch: 425984 of 524288 bytes at core:m1 (line 14): W.s 262144, product.s 131072, x.s 32768
{"files": 1, "instrs": 8, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

`moonlet show` has the lines of one round between two rules, and says if the rounds need different memory:

```console
$ moonlet show examples/matmul-4-cores-rounds.system.moonlet --device 1
device 1  core:1      16 steps, the same on devices 0-3
its cells: h 128..255 of 512
step               makes      shape here(whole)         bytes   dram ×4  scratch
ld1    load        x          tok:256 h:128(512)      128 KiB   512 KiB        0
ld2    load        W          h:128(512) o:512        256 KiB  1536 KiB        0
cp1    copy        W.s        h:128(512) o:512        256 KiB  1536 KiB  256 KiB
lp1    loop        product.p  tok:256 o:512           512 KiB
       └ product.p is the product.i of all rounds, one after the other along tok
-- i = 0..3: these 3 steps 4 times, the same bytes each time -------------------
  cp2  copy        x.s        tok:64(256) h:128(512)   32 KiB  2688 KiB  288 KiB
       └ reads only tok:64(256) of x, another piece in every round of i
  m1   matmul      product.s  tok:64(256) o:512       128 KiB  2560 KiB  416 KiB
  cp3  copy        product.i  tok:64(256) o:512       128 KiB  3072 KiB  384 KiB
--------------------------------------------------------------------------------
ar1    all_reduce  product    tok:256 o:512           512 KiB  4096 KiB        0
       └ with 0 2 3, over noc
returns product
most in dram: 4 MiB of 16 GiB for 4 devices, at ar1: product.p 2 MiB,
    product 2 MiB
most in scratch: 416 KiB of 512 KiB, at m1 in round 0 of i: W.s 256 KiB,
    product.s 128 KiB, x.s 32 KiB
```

`tok:64(256)` is the piece of a round, and `h:128(512)` that of a core. The text below `cp2` says which one is which.

Such a file can be written by hand and checked. `moonlet run`, `compare` and `time` do the rounds one after the other ([more](running.md#loops-over-pieces)). `moonlet compile` does not write one yet. The rules are in [SPEC 1.7](../SPEC.md#17-loops-provisional).

### What it does not find

**It checks that the text fits together, not that it is what you meant.** It does not notice `mul` where `add` was meant, because the types are the same. [`moonlet same` and `moonlet compare`](comparing.md) can.

## What each device does

A line of the IR is about all devices at once. `moonlet show` prints what that means for each of them. Without an option it shows all, with one column for those that do the same. In [`prep-2-chips.system.moonlet`](../examples/prep-2-chips.system.moonlet), a CPU prepares the input for two chips:

```console
$ moonlet show examples/prep-2-chips.system.moonlet
examples/prep-2-chips.system.moonlet: 3 devices, 2 different programs

         devices 0 1 (train)                 device 2 (prep cpu:0)
load     ·                                   2 values, 576
compute  ·                                   1: matmul
mv1      move x                              move x  tok:8 hidden:4, 256  2→0 1
         tok:8 hidden:2(4), 128
         2→0 1
load     1 value, 256                        ·
compute  1: matmul                           ·
ar1      all_reduce y                        ·
         tok:8 ffn:16, 1024
         among 0 1
return   y                                   ·

in all   pcie ×1, gives 0, gets 128          pcie ×1, gives 256, gets 0
         nvswitch ×1, gives 1024, gets 1024
held     2048, at ar1                        832, at m1
```

- A row with a name, such as `ar1`, is communication: the instruction, the shape and the bytes on one device, and who takes part. `2→0 1` means that device 2 sends to devices 0 and 1.
- `compute` is everything between two such rows, and `·` means that these devices do nothing there.
- `gives` and `gets` count the value on one device before and after the line. In an `all_gather`, what a device gets includes its own piece, which nobody sent.
- `held` is the most that a device has at once. If the topology has memories, each has a row instead.

With `--device`, it shows one device step by step:

```console
$ moonlet show --device 1 examples/matmul-4-cores.system.moonlet
device 1  core:1      7 steps, the same on devices 0-3
its cells: h 128..255 of 512
step            from    makes     shape here(whole)   bytes  dram ×4 scratch
ld1  load               x         tok:64 h:128(512)  32 KiB  128 KiB       0
ld2  load               W         h:128(512) o:512  256 KiB 1152 KiB       0
cp1  copy       ld1     x.s       tok:64 h:128(512)  32 KiB 1152 KiB  32 KiB
cp2  copy       ld2     W.s       h:128(512) o:512  256 KiB 1024 KiB 288 KiB
m1   matmul     cp1 cp2 product.s tok:64 o:512      128 KiB        0 416 KiB
cp3  copy       m1      product.p tok:64 o:512      128 KiB  512 KiB 128 KiB
ar1  all_reduce cp3     product   tok:64 o:512      128 KiB 1024 KiB       0
     └ with 0 2 3, over noc
returns product
most in dram: 1152 KiB of 16 GiB for 4 devices, at ld2: W 1 MiB, x 128 KiB
most in scratch: 416 KiB of 512 KiB, at m1: W.s 256 KiB, product.s 128 KiB,
    x.s 32 KiB
```

- `h:128(512)`: the device has 128 of 512 cells.
- `from` names the steps that made the inputs. It is left out if the table would be too wide.
- The last columns say what is in each memory during a step, counted as in [`moonlet check --memory`](#the-memory-of-a-device). `dram ×4` is shared by four devices, and has the bytes of all of them.
- Steps that are repeated for every layer are shown once, with `@l` for the layer.

The [tools reference](tools-reference.md#showing-a-plan) has the details.

## Why a line communicates

`moonlet why` answers three questions about one line of communication: what the value is like before it, what made it so, and who needs it to be different. [`rack.place.moonlet`](../examples/small-mlp/rack.place.moonlet) splits a small model in two ways, over boards and over the cores of a board:

```console
$ moonlet compile examples/small-mlp/rack.place.moonlet -o rack.system.moonlet
$ moonlet why rack.system.moonlet bus:ar1
bus:ar1  all_reduce mlp.p → mlp.s  among core, over bus
  state      +core: each core has only a part of the sum
  made by    m2 matmul sums over ffn (sum ffn), and ffn is split over core
             m1 matmul, e1 silu keep ffn
             ld2 load up, ld3 load down read only the device's piece of ffn
  needed by  the result mlp must be the complete sum
             on the way, ag1 all_gather passes it on
$ moonlet why rack.system.moonlet cable:ag1 --place examples/small-mlp/rack.place.moonlet
cable:ag1  all_gather mlp.s → mlp  among board, over cable
  state      tok:8/board: each board has 1 of 2 pieces of tok
  made by    m1 matmul, e1 silu, m2 matmul keep tok
             ar1 all_reduce passes it on
             ld1 load x reads only the device's piece of tok
  needed by  the result mlp is returned whole
  begins at  examples/small-mlp/rack.place.moonlet:5: board: tok
```

The first line is there because each core has only a part of a sum, and the second one because each board has only a piece. The IR does not name the placement. With `--place`, the answer ends with the line of the placement that asked for the split.

- *Sums*, *keeps* and *needs all of* are the rules `sum`, `keep` and `whole` that the definition of an instruction gives its axes ([SPEC 1.5](../SPEC.md#15-instructions-that-a-file-defines-provisional)). So the answer is the same for an instruction that only an `op` line defines.
- An axis is followed under its other names too, through `rename`, `flatten` and `unflatten`: `e3 rename keeps tok as t`.
- *On the way* are the lines that would do the same with the value as it was before.

It states what is in the file and gives no advice. If every line that reads a value needs only a piece of it, it says that. The [tools reference](tools-reference.md#why-a-line-is-there) lists what it cannot answer.
