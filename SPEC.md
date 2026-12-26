# Moonlet IR: grammar and state rules

This document defines the text of Moonlet IR, what a value means on each device, and the rules a program must follow. The rules can be checked without running the program. Points that are not decided are collected in section 6.

- Every rule has a name (`F1`, `OP2`, …). The verifier reports these names, and the sample corpus (section 7) uses them.
- The IR is young and its format may change. The `split` line (1.3), named programs with `move` (1.4), `op` lines (1.5) and loops (1.7) and memory (3.10) in particular are provisional.

## 1. Grammar

A program is one text file, the *system file*. It holds the topology, i.e. the levels, links and switches of the machine, and the instructions. Section 1.1 defines the symbols and the instructions of a line; 1.2 builds the file from them.

In the grammar, `"…"` is literal text, `[ ]` is optional, `( )*` is zero or more, `( )+` is one or more. Spaces are significant everywhere.

### 1.1 The symbols and instructions of a line

Every instruction belongs to a *binary*: one kind of part of the machine that executes instructions. There are three kinds of binary: the leaf, i.e. the device that computes (`chip`); link kinds (`nvswitch`, `ib`); and other elements such as switches and network cards (`sw.node`, `nic`).

```
line       = id ": " instruction " → " result (", " result)* ["  after(" ref (", " ref)* ")"]
result     = value " : " type
ref        = binary ":" id
binary     = name ("." name)*                               e.g. chip, sw.node
id         = name ["@" layer]                               e.g. m1, ld1@3
value      = name ["@" layer] ("." name)*                   e.g. y.p, W@0, r@1.to2
layer      = number, or the name of a loop (1.7)            e.g. 3, l
type       = "{" [axis (", " axis)*] "}" " " element tail [" in " memory]        the memory that it is in (3.10), e.g. in scratch
element    = name ["(" name ")"]                            how a cell is stored (3.8), e.g. bf16
axis       = name [":" size ["▹" padded]] ["/" split]
           | name ":.." bound ["▹×" parts] ["/" split]              an upper bound (1.6), e.g. tok:..4096▹×8/chip
split      = digit  or  "(" digit ("·" digit)+ ")"          most significant digit first
digit      = level  or  level "." letter                    a to z (1.3), e.g. node, chip.a
tail       = [" ^" (" +" digit)* or (" +" digit or " ^" digit)+] (" @" digit ":" number)*
operand    = value "[" [name ["/" split] (", " name ["/" split])*] "]"
```

A name consists of Unicode letters, digits and `_`. Numbers have no leading zeros. A *decimal* is a number that need not be whole, such as `1e-5` (below). Suffixes of value names (`.p`, `.to2`) have no meaning.

The core instructions:

| Executed by | Form |
|---|---|
| leaf | `load X ← ext`; `load X[<axis>:<size>=<k>, <axis>, …] ← ext` (below) |
| leaf | `matmul A[…], B[…] contract=<axis>[,<axis>…]` |
| leaf | `mul A[…], B[…]`; `add A[…], B[…]`; `sub A[…], B[…]`; `div A[…], B[…]`; `maximum A[…], B[…]`; `minimum A[…], B[…]`; `reciprocal A[…]`; `sqrt A[…]`; `silu A[…]`; `exp A[…]`; `log A[…]`; `erf A[…]`; `cos A[…]`; `sin A[…]` |
| leaf | `scale A[…] by=<decimal>`; `offset A[…] by=<decimal>`; `clamp_min A[…] by=<decimal>`; `clamp_max A[…] by=<decimal>` |
| leaf | `rmsnorm A[…] over=<axis> eps=<decimal>`; `softmax A[…] over=<axis>`; `rotate_half A[…] axis=<axis>` |
| leaf | `rename A[…] <old axis>→<new axis>`; `unflatten A[…] <axis>→<axis>:<size>,<axis>:<size>,…`; `flatten A[…] <axis>,<axis>,…→<axis>`; `select A[…] axis=<axis> index=<k>`; `cut A[…] <axis>→<axis>:<size> from=<k>`; `join A[…], B[…], … <axis>,<axis>,…→<axis>`; `lookup E[…], ids[…] axis=<axis>`; `update E[…], ids[…], x[…] axis=<axis>` |
| leaf | `amax A[…] over=<axis>`; `topk A[…] over=<axis> k=<axis>:<size>`; `sum A[…] over=<axis>`; `sumsq A[…] over=<axis>`; `rmsnorm_apply A[…], SS[…] over=<axis> eps=<decimal>` |
| leaf | `position axis=<axis>`: the number of each entry of the axis, from 0. It reads nothing |
| leaf | `causal_inf S[…], P[…], T[…]`; `causal_zero S[…], P[…], T[…]`: a cell of S where T ≤ P, and −∞ or 0 elsewhere |
| leaf | `convert A[…]`: the same values in the element type that the result has (3.8) |
| leaf | `pad X axis=<axis> <actual>→<padded>`, with an upper bound `..<bound>→×<parts>` (1.6); `trim X axis=<axis>` |
| link | `all_reduce X group=<group> op=sum order=[0 1 …]`, or `order=any`; one stage within a level: `group=<level>[{0 1}{2 3}]` |
| link | `all_gather X group=<group> axis=<axis> order=[0 1 …]` |
| link | `all_to_all X group=<group> from=<axis> to=<axis> order=[0 1 …]` |
| link | `send X group=<digit>[·<digit>…] from=<k>[·<k>…] to=<k>[·<k>…]` |
| switch element | `switch_reduce X group=<group> op=sum order=[0 1 …]`, or `order=any` |

`<group>` says in what the devices differ that work together: `chip` for all of a level, or some of the digits of a divided level (1.3), such as `chip.b` or `chip.a·chip.c`, the outermost first (L12).

Only compute instructions write operands with brackets, and a `load` that reads one entry of an input. Every other `load`, `pad`, `trim` and communication write just the name of the value.

**One entry of an input.** An input can have the weights of all layers, of which a device needs only its own:

```
chip:ld1: load w[layer:4=0, h] ← ext → w@0 : {h:8/chip} f64
```

- The brackets have the axes of the whole input in their order, each once. Those with `:<size>=<k>` have this size, and only entry k of them is read, counted from 0. There is at least one of these, in any place. The others are only named: the result says their sizes.
- The result does not have the axes with an entry. It has the others in the same order, and can have any name.
- What else the type says means the same as in a `load` without brackets: with `/chip` a device reads its own piece, `^` says that some read the same, and with `@node:0` only the devices of that node read anything.
- The input here is `w : {layer:4, h:8} f64`, and has to be given with exactly that shape, whichever entries are read. All lines that read `w` say the same about it. A device needs memory only for the cells that it reads.
- In a loop, the name of the loop can stand for the number (1.7).

**Decimals.** `eps=` and `by=` are numbers, each an `f64`. They are always written; without one, the line is an error that says what to add. `by=` can be negative (`by=-0.5`) or infinite (`by=inf`, `by=-inf`), and `eps=` cannot. An instruction that is `linear` (1.5), such as `scale`, needs finite numbers: of a partial sum, ∞ · 2 + ∞ · −1 is NaN, and ∞ · (2 − 1) is not. Zero has no sign. There is one canonical text: the shortest one that is read as the same `f64`, with an exponent (`1e-5`) or without (`0.5`), and without if both are equally long (`0.01`). Other forms, such as `0.00001`, `1E-5` and `1e-05`, can be read and are printed in the canonical one. A number that is too large for an `f64`, or so small that it would be read as 0, is an error.

**Outside the core form.** The following can be read and printed, but this document defines no state rules for them, and the verifier only notes them:

- `load X ← ext at=<digit>:<k>[,<digit>:<k>…]`: only the device at these coordinates reads the input.
- `scatter X group=<level> root=<k> axis=<axis> order=[…]` and `broadcast X group=<level> root=<k>`.
- `rename` with a range condition on the new axis: `rename A[…] {tok → t:tok ≤ <bound>}`, or `rename A[…] {tok → t:tok | <condition> ∧ …}` where a condition is `t ≤ <bound>` or `same <name>(tok, t)`. A bound is an axis (`tok`) or a table looked up by an axis (`slot[tok]`).
- An axis without a size (`{tok}`).

All core instructions have one result. Only an instruction that a file defines (1.5) can have several.

`copy A[…]` brings a value into another memory of the device (3.10).

Every other instruction name is an error, unless the file defines it (1.5) or the program that reads the file has added it to its table (`moonlet::ops::Instructions`).

### 1.2 The system file

The names of the files say what is in them:

| Ending | Content | Written by |
|---|---|---|
| `.logical.moonlet` | the model, without devices | people, or the Python package |
| `.topo.moonlet` | the topology: levels, links and switches | people |
| `.place.moonlet` | the placement: which axis is divided over which level | people |
| `.system.moonlet` | the system file, which this document defines | `moonlet compile` |

In a folder, commands find a model, a topology and a placement by these endings. Otherwise they are only a convention: a command reads a file with any name.

Symbols not defined here are those of 1.1.

```
file         = "topology" newline ("  " topology line)+ blank line
               "program" newline ("  " split line)* ("  " program line)* "  return " value (", " value)* newline
program line = binary ":" line                    e.g. nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : … after(chip:m1)
split line   = see 1.3

topology line (in this order; levels from the inside out):
  "level " name " device"
  "level " name " = " name " × " number "  " link ["  " shape]     a group
  "level " name "[" number "] = " name " × " number "  " link      only the group with this number is different
  "insert " name " = " name " × " number " in " name ["  " link]   a level between two others
  "element " binary "[" range (", " range)* "] " kind
  "edge " end " — " end "  " link ["  replace " level]
  "memory " name " of " level "  " kind " size=" number unit (" " key "=" number)* ["  from " memory [" bw=" bandwidth]]
  "compute " instruction (", " instruction)* " in " memory (", " memory)*
link         = kind [" bw=" bandwidth]                             in one direction
bandwidth    = number ["." digits]                                 GB/s, 10⁹ bytes per second; above 0
shape        = "ring" | "line" | "full"                            how the members are joined, without a switch
unit         = "KiB" | "MiB" | "GiB"                               the largest one that needs no fraction
range        = number | number ".." number | variable
end          = binary "[" index (", " index)* "]"                  index = (number | variable) ("/" number)*
```

- **Meaning of topology lines.** `level node = chip × 8  nvswitch bw=900` says that one `node` groups 8 `chip`, joined by `nvswitch` links to a switch element `sw.node`. `element` and `edge` add elements and links beyond that. In an `element` or `edge` line, the variable `n` is the number of the group just above the device and `c` the device number inside it; another variable takes the range of the `element` at that position. `c/2` divides rounding down. An `edge` line that joins elements only with themselves, such as `edge chip[0] — chip[0]`, is an error. `replace <level>` removes the links that the `level` line made. An `insert` without a link shares the links of the level around it and adds no switch.
- **Levels without a switch.** With a shape at the end, the level line makes no switch, and joins the members of each group directly: `ring` member k with k+1 and the last with the first, `line` only k with k+1, `full` every member with every other one. A ring of two members has one link. If the members are groups of an inner level, each device is joined with the device at the same place in the other member. So a grid has a level for each direction: in

  ```
  level core device
  level row = core × 4  wire bw=100  ring
  level grid = row × 4  wire bw=100  ring
  ```

  the cores of a row make a ring, and so do the cores at the same place of the four rows. `group=core` is then the communication within a row and `group=row` that within a column. A level with a shape cannot have an `insert` in it or a group that is different. An `edge` line between two devices whose kind is that of a level it replaces is an error: the IR could not tell such links from links that join the level evenly, and the shape says it instead.
- **Bandwidths** need not be whole: 1 Gb/s Ethernet is `eth bw=0.125`. There is one canonical text, without zeros at the end and without a point if the number is whole: `1.25` and not `1.250`, `1` and not `1.0`. At most 9 digits follow the point, so a bandwidth is a whole number of bytes per second and is kept exactly. There is no exponent, and 0 is an error: if a bandwidth is not known, `bw=` is left out.
- **`memory scratch of core  scratchpad size=512KiB  from dram bw=32`** says that every `core` has a memory `scratch`. `of` names the device or a level, and the devices of a group share a memory that is `of` it. `from` names the memory that this one exchanges values with, and the bandwidth between them. Exactly one memory has no `from`: the *default memory*, where every value is that does not say otherwise. The kind says who fills the memory. A `dram` and a `scratchpad` are filled by the instructions of the program, and `align=64` rounds the bytes of a piece up to a multiple of 64. A `cache` is filled by the hardware, so no value can be `in` it. A program in Rust can add kinds (`moonlet::memory`).
- **`compute matmul, mul in scratch`**: the devices compute these instructions only with values that are in one of the memories named. An instruction without such a line can be computed in any memory. A name that is not known is only noted, because the topology can be meant for other programs too.
- `memory` lines cannot be combined yet with a group that is different, with other devices added by `element` lines, or with named programs (1.4).
- A separate `.topo.moonlet` file has the same lines. People write it by hand, so spacing, line order, `#` comments and zeros at the end of a bandwidth (`1.250`) are free, and `×` and `—` can be typed as `x` and `--`, with a space on both sides. Inside a system file the canonical text above is required, without comments.
- Binaries without instructions are not written. The topology says which binaries exist: the element names, and the link kinds that remain after `replace`.
- `return` names the values that come out of the program, at least one: `return y, k.new, v.new`. The order is that of the text, and each keeps its name, so each can be found by it.

**Order of instructions.** Keep the order of lines within each binary, and compare only the first remaining instruction of every binary. Among those whose `after` instructions are all written, write one from **a binary other than the leaf first, then the smallest binary name**, and repeat. So whatever `after` names always comes earlier, and communication is written as soon as the value it reads is there. For execution, only `after` orders the lines. A runtime that computes while it communicates keeps the order within each binary, and a loop has the binaries of all its lines for itself until it ends. So where a line stands says what is hidden behind what, but never what a value is. One rule follows the order of the text: ME4 (3.10) says what fits if the lines are executed in this order. A backend that executes them in another one must see for itself that the values fit.

- If the order within a binary contradicts `after` so that every first instruction is blocked, an instruction that is not blocked is moved forward by the same rule. The canonical order is the result of running the procedure once more on that order.
- A cycle in `after` (F6) cannot be resolved, so the first instruction of the first binary by the same rule is simply written. An `after` that names a missing instruction (F5) is not waited for. The verifier reports both mistakes.

Reading is strict. A single space or line out of canonical form is an error (F1), so text that is read and printed again is the same byte for byte. The exceptions are decimals (1.1) and the order of a sum (3.4), of which other forms can be read. `moonlet check` reports such a line, with its canonical form.

### 1.3 One level used as several digits (provisional)

> **This line is a proposal. It is implemented so that programs which need it can be written, but the syntax has not been settled and may change.**

If a placement uses the 8 chips of a node as 4 · 2, the program starts with one line per such level:

```
split line = "split " level " = " digit ":" number (" × " digit ":" number)+          e.g. split chip = chip.a:4 × chip.b:2
```

The first digit is the outer, most significant one. In the example, for chip c, `chip.a` is c div 2 and `chip.b` is c mod 2.

- **Names.** The digits are named `a`, `b`, `c` and so on in the order of the line, and every other order is a read error. So one program still has one text. There are at most 26.
- **Counts** are only in this line. Two digits can have the same count: `split chip = chip.a:2 × chip.b:2`.
- **No other name looks like this.** The names of levels, axes and loops have no dot. A value can be called `chip.a`, but no value stands where a digit does.

### 1.4 Several programs in one file (provisional)

> **This syntax is provisional. It is a first step, implemented to find out whether it is enough, and may change or go away.**

Different groups of devices can do different work, for example a CPU that prepares what the chips use. Each group then has a program with a name:

```
file       = "topology" newline ("  " topology line)+ (blank line program)+
program    = "program " name " on " kind "[" span (", " span)* "]" newline ("  " program line)+ ["  return " value (", " value)* newline]
span       = number  or  number ".." number                       both ends included, e.g. chip[0, 0..3]
ref        = [program name "/"] binary ":" id                     in after, e.g. prep/cpu:m1
instruction: "move " value " from=" program name
```

```
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load raw ← ext → raw : {tok:8, feat:6} f64 ^
  cpu:ld2: load P ← ext → P : {feat:6, hidden:4} f64 ^
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} f64 ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip} f64  after(prep/cpu:m1)
  chip:ld1: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(pcie:mv1, chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
```

- **Kinds of devices.** An `element` line whose kind is `device` adds things that compute, here `cpu`. The kind in the `level … device` line is the first one.
- **Which devices.** The numbers after `on` are the coordinates of the element, outermost first. A range makes a level of the program: in `chip[0, 0..3]` the program has one level, `chip` with 4 devices, and no `node`. A number has the name of the level at its place, counted from the outermost; the innermost place, that of the devices themselves, has the name of the kind. So with one level of nodes, `cpu[n, i]` has the levels `node` and `cpu`, and `cpu[n]`, one per node, only `node`. Types, groups and marks speak only of the levels of their own program, so `^` means the same value on all devices *of that program*.
- **Names.** Every program has its own values and instruction names. The same name in two programs means two things.
- **`move x from=prep`** belongs to the program that receives. It takes the whole value `x` from the only device of `prep`, and every device of its own program gets the piece that the output type says. Its binary is a link kind on the way. `after` names, with `prep/`, an instruction of the sender.
- **Order.** There is one canonical order for the whole file, not one per program: the procedure of 1.2 is applied to the binaries of all programs together, with other binaries than the leaves first, then the earlier program, then the smaller binary name. Each program is written in the order in which its lines appear there. If each program were ordered by itself, two programs that send to each other could both start with a `move` and wait for each other forever.

A file with one `program` without a name is what 1.2 describes; nothing about it changes. The rules are in 3.7, together with what is not supported yet.

### 1.5 Instructions that a file defines (provisional)

> **This syntax is provisional and may change or go away.**

A file can use a compute instruction that is not in the table of 1.1 if it says how the instruction treats axes. Any tool can then check, split and join the file without knowing the instruction. The definitions stand between the topology and the first program:

```
file        = "topology" newline ("  " topology line)+ blank line
              [("op " definition newline)+ blank line] program …
definition  = name " " operand (", " operand)* (" " attribute ("=number" or "=decimal"))* " → " made (", " made)* [" " clause (", " clause)*]
operand     = name axes
made        = axes [" " element]                                the element type of this result (3.8)
axes        = "{" ["*"] [", "] [attribute ["..."] (", " attribute ["..."])*] "}"
clause      = ("keep" | "sum" | "whole") " " (attribute | "*")  or  attribute " ≤ " attribute
            | "linear " (name | "(" name (", " name)+ ")")     operands that can be partial sums
```

```
op sort x{*, over} → {*, over} whole over
op top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over

program
  chip:ld1: load x ← ext → x : {tok:8/chip, expert:6} f64
  chip:t1: top_k x[tok/chip, expert] over=expert k=best:2 → v.s : {tok:8/chip, best:2} f64, i.s : {tok:8/chip, best:2} i32  after(chip:ld1)
  …
```

- **Axes.** A name in braces is an attribute of the instruction, and its value is the axis: `over=expert`. With `...` it is a list of axes, `contract=a,b`. `*` stands for all other axes. An axis in several operands must have the same size and split in all of them.
- **What happens to an axis that is split.** `keep`: the pieces are computed alone, and the results are split the same way. `sum`: the axis is not in the results, and a digit d that splits it becomes `+d`. `whole`: the axis must be neither split nor padded. `*` is kept if nothing else is said. **A named axis without a clause is whole**, which can cost communication but never gives wrong values.
- **New axes.** `k ≤ over`: the results have a new axis in the place of `over`. The instruction gives its name and size, `k=best:2`. No operand has an axis of that name. The size is not larger than that of `over`, which must be whole.
- **Numbers.** `low=number` is an attribute that is a whole number, and `eps=decimal` one that need not be whole (1.1). It can be infinite, unless it is called `eps` or the definition has a `linear`. They have no effect on types.
- **Element types.** A result can have one, as the numbers of `top_k` above: `{*, k} i32`. It is one whose values can be added. A result without one follows the rule for all instructions that compute (3.8). If all results have one, the operands need not have the same.
- **On a line**, the attributes follow the operands in this order: axes of operands, new axes, numbers, each in the order in which the definition first names them. There are as many results as the definition has.
- **Partial sums.** Without a clause, no operand can be one (O3). `linear a`: `a` can be a partial sum over a digit d, and the results are partial sums over d then. The other operands must be the same for all numbers of d: neither split by d nor partial over it. `linear (a, b)`: both together, and not one of them alone. So `mul` is `linear a, linear b`, and `add` is `linear (a, b)`. An operand can be in several clauses, as in `op fused a{*}, b{*}, c{*} → {*} linear (a, c), linear (b, c)` for a · b + c.
- **Padding of an axis that is kept** stays in the type. Every backend must leave 0 in the padded cells, for these instructions and for core ones such as `softmax` (3.3). `moonlet check` cannot see whether it does; `check_rules` below can.
- **The order of the axes** of a result is not that of the definition, but that of OP2 (3.3); a new axis is in the place of the old one.
- **What cannot be written like this:** an instruction whose result depends on a split in another way, such as `lookup`, `update`, `rename`, `unflatten`, `flatten`, `cut`, `join` or `pad`. A program in Rust can register those with code for their rule (`moonlet::ops`).
- **Communication** cannot be written like this either. A program in Rust can add an instruction of its own, with the same three things that the ones of 3.4 have: what the result must be, which devices take part, and which binaries can execute it. `load`, `send`, `move` and `loop` are the structure of a program, and there are no others like them.
- **Errors (F2).** An instruction that nobody defines, two definitions of one name in a file, and a definition of a core instruction, or of one registered in the program that reads the file, that differs from it. The error gives the line and the name, and for an unknown instruction what to do.

The definition is a claim about what the instruction computes, and nothing in the file can show that it is true. `moonlet_runtime::check_rules` compares it with an implementation, with padded axes too.

### 1.6 Sizes that are known when the program starts

An axis can have an upper bound in the place of its size. The size is then found once, when the program starts, and does not change until it ends. It is at least 1 and at most the bound, and all devices use the same one.

```
{tok:..4096, hidden:4}                                     at most 4096 cells
{tok:..4096▹×8/chip, hidden:4}                             padded to a multiple of 8, and split
pad x axis=tok ..4096→×8                                   makes the second from the first
```

- **Padding.** `▹×8` pads to the smallest multiple of 8 that fits. For n cells this is ⌈n / 8⌉ · 8, the same formula as for a size that is known before (L3). If n is a multiple of 8 already, nothing is added.
- **Meaning.** For each n, the program is the one with n in the place of the bound: `tok:..4096▹×8/chip` stands for `tok:5▹8/chip`, and for 8 cells for `tok:8/chip`.
- **Where n comes from.** From the inputs that have the axis, which must agree. `rename` gives the new axis the size of the old one. A program does not start if an input has more cells than the bound, or none.
- **Memory.** The bound, padded, is the most that a program can need. Estimates of memory and time count with it. A run uses only what the size at hand needs.
- **Rules.** A bound is compared as it is written: `tok:..8` and `tok:8` are different (N2). A split axis with a bound must be padded, also if the bound divides (L2).
- **Refused, because it can be wrong for some n:** `rotate_half` over such an axis (PM3), `select` of an entry (SL1), a new axis in its place such as that of `top_k`, `unflatten` (UF1), and an element type whose groups are along it (DT3). **Refused because it is not supported yet:** `flatten` (FL1), and `cut` and `join` along it (CT1, JN1).
- **What runs them:** `moonlet run`, and the executables of `moonlet build`. `moonlet same` with two systems and `moonlet run --times` refuse them so far.

### 1.7 Loops (provisional)

> **This syntax is provisional and may change or go away.**

A loop does the same lines several times. It writes layers that do the same work once, and it goes through a large value piece by piece, so that a small memory has to hold only one of them:

```
loop line  = id ": loop " name ":" rounds [" ahead=" number] [" carry " value "=" value (", " value "=" value)*]
             " → " result (", " result)* ["  after(" ref (", " ref)* ")"]
rounds     = number                                            that many, counted from 0
           | number ".." number                                both ends included; the first is not 0
body       = (a program line or a loop with its body)+  "yield " value (", " value)*
```

The leaf executes a loop line. Its body follows it, with every line indented by two more spaces:

```
  chip:lp1: loop l:3 carry h@l=embed → r@2 : {tok:4, hidden:16} f64 ^  after(chip:e1)
    chip:ld1@l: load w@l ← ext → w@l : {hidden:16} f64 ^
    chip:e1@l: mul h@l[tok, hidden], w@l[hidden] → r@l : {tok:4, hidden:16} f64 ^  after(chip:ld1@l)
    yield r@l
```

- **Rounds.** `l:3` does the body for l = 0, 1, 2, and `l:16..31` for 16 to 31. Without `ahead`, all lines of a round finish before the next round starts. `@l` stands for the number of the round, so `w@l` is `w@0`, then `w@1`. In `load w[layer:4=l, h] ← ext → w@l`, the round l reads entry l of the one input `w`, while `load w@l ← ext` reads another input in every round.
- **`carry h@l=embed`.** In the first round `h@l` is `embed`, and in every other one what the round before yielded. After the last round, what it yielded is the result. The first yielded values and results are those of what the loop carries, in the same order.
- **Pieces.** The name of a loop can stand where a digit stands: `tok:256/i` is the i-th of the pieces of `tok`, `/(core·i)` the i-th piece of what each core holds, and `+i` a part of a sum over the rounds. Every device does all rounds, so the name of a loop cannot stand in `^`, `@` or `group`, and that a value is the same in every round is not marked. `^` says nothing about rounds: `f32 ^ +i` is the same on every device, but still only a part of the sum over the rounds.
- **What a loop does not carry.** The other yielded values and results come after those. If the yielded value has `/i`, the result is the pieces of all rounds, joined in the order of the rounds. If it has `+i`, the result is their sum: it starts as the value of the first round, the others are added in their order, and it is rounded to the element type after each one. So its last digits can differ from those of the same sum without a loop. A yielded value with neither is an error, because only that of the last round would remain.
- **Pieces and changing values.** A line can read a piece together with a value that is another one in every round, such as `s` below. It cannot cut such a value with the same loop, because the pieces would be those of different values (LP7). A loop inside of the round can cut it.
- **What the body sees.** Its own values, those that the loop carries, and all values around the loop. What the body makes is not seen outside; only results are.
- **`after`** in the body names only lines of the same body. The loop line waits for everything that its body reads from outside, and lines outside wait for the loop.
- **Order.** The canonical order of 1.2 applies to every body by itself. In the lines around it, a loop is one instruction of the leaf.
- **Devices.** The devices of the result do every round, all of them, so a body can communicate within groups. A pipeline has a loop for each stage and a `send` between them.
- **Names** in a body differ from those around it. Two loops next to each other can use the same ones.

Here every round multiplies one piece of `x` with a state that goes from round to round. `y` is all the pieces, and `s8` the last state:

```
  chip:lp1: loop i:8 carry s=h0 → s8 : {h:4} f32 ^, y : {t:8, h:4} f32 ^  after(chip:ld1, chip:ld2)
    chip:e1: mul x[t/i, h], s[h] → y.i : {t:8/i, h:4} f32 ^
    chip:e2: silu s[h] → s.n : {h:4} f32 ^
    yield s.n, y.i
```

If the axis does not divide by the number of rounds, `pad` fills up the last one, as it does for devices: `tok:250▹256/i` with 4 rounds of 64 cells (L3).

**Rounds that overlap.** With `loop i:8 ahead=2`, a round can begin when the round three before it has ended, so at most 3 rounds are begun and not over. A device that computes while it communicates (1.2) then has something to compute while it waits:

```
  chip:lp1: loop i:4 ahead=2 → y : {t:8, h:4} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:m1: matmul x[t/i, h], u[h, f/chip] contract=h → a : {t:8/i, f:16/chip} f32
    chip:m2: matmul a[t/i, f/chip], d[f/chip, h] contract=f → p : {t:8/i, h:4} f32 +chip  after(chip:m1)
    nvswitch:ar1: all_reduce p group=chip op=sum order=[0 1] → q : {t:8/i, h:4} f32 ^  after(chip:m2)
    chip:e1: mul q[t/i, h], s[h] → r : {t:8/i, h:4} f32 ^  after(nvswitch:ar1)
    yield r

chip      m1₀ m2₀ m1₁ m2₁ e1₀ m1₂ m2₂ e1₁ …
nvswitch          ar1₀    ar1₁        ar1₂ …
```

- **The values are those without `ahead`,** and a runtime may do the rounds one by one. In every round, `after`, what a line reads and what the loop carries mean the same. A sum over the rounds is added in their order.
- **Stages.** A line is in stage n if it comes after n communications of its round, one after the other. It is never in an earlier stage than the line of its binary before it, so within a round every binary keeps the order of the text.
- **Turns.** Round r does its stage n in turn r·p + n. Within a turn, the youngest round comes first, and within a round the order of the text holds. This one order is that of every binary, on every device.
- **The pace p** is the smallest number from 1 on for which at most `ahead` + 1 rounds have turns at one time, and every value that the loop carries is made in an earlier turn than those that read it. If it is made only after all communication of the round, nothing overlaps but the last stage.
- **Two devices never wait for each other,** because the order is one and the same for all of them, and a line waits only for earlier ones.

There is no way to stop a loop early. The rules are in 3.9.

## 2. What a state means

For every digit of a level, a value is in one of four states. The name of a loop is a digit for the first two (1.7): its rounds take the place of the group.

| Written | Meaning |
|---|---|
| `axis/d` | concatenating the pieces of the group d along the axis gives the whole value |
| `+d` | the sum over the group d is the whole value (a partial sum) |
| `^d` | the value is the same for every d (replicated), bit for bit. `^` alone: for every digit of every level |
| `@d:k` | only the devices whose number on d is k hold the value (the owners) |

With `+a ^b`, devices that differ only in b hold the **same part** of the sum. It is not enough that the sum over a is right for every b: the stages of L9 take each part from any device that has it.

The size of the piece on one device = padded size (or actual size, if not padded) ÷ the product of the counts of the digits in the split. The number of the piece is the mixed-radix number in the order written: with `/(node·chip)`, device (n, c) holds piece n·C + c; with `/(chip·node)`, piece c·N + n. Where the digits `chip.a` and `chip.b` sit inside the device number is stated by the line of 1.3 (see 6.7).

Padding `ffn:16▹18` means that the axis has 16 actual cells, extended to 18 with cells that hold 0. Padded cells are always 0, so no text says it (PD3).

A `load` can pad an axis that it splits. The input has only the actual cells. A device reads those of its own piece and has 0 in the rest:

```
chip:ld1: load W ← ext → W : {h:49▹50/chip, c:3} f32        2 chips: chip 0 reads the rows 0 to 24, chip 1 the rows 25 to 48 and adds one of zeros
```

An input that is loaded whole and then padded with `pad` means the same, but every device needs memory for all of it.

## 3. Rules

Classes: **T** can be judged from the program section alone. **L** needs the topology section too. **U** is undecided (section 6).

### 3.1 Names, dependencies, marks

| Rule | Content | Class |
|---|---|---|
| F1 | Every line has the form of section 1, and the lines are in the canonical order of 1.2 | T |
| F2 | The instruction name is known | T |
| F3 | `<binary>:<id>` is unique | T |
| F4 | A value name is made by one instruction only | T |
| F5 | The instruction that `after` names exists | T |
| F6 | `after` forms no cycle | T |
| F7 | Some instruction makes every value that is read (inputs are made by `load`) | T |
| F8 | The instruction that makes a value is an ancestor, through `after`, of every instruction that reads it | T |
| N1 | In one value, every level is in exactly one of `/`, `+`, `^` and `@`, and only once. Of a level that is used as several digits (1.3), every digit is. `^` alone says that all levels are the same, and is the only way to write that. A loop (1.7) is no level: `f32 ^ +i` is right | T, levels: L |
| N2 | Axes of the same name have the same actual size, or the same upper bound (1.6), everywhere, also in the brackets of a `load` | T |
| N3 | The padded size is larger than the actual size. With an upper bound: `▹×k` has a k of at least 2 | T |

### 3.2 Operands

| Rule | Content | Class |
|---|---|---|
| O1 | The axes in brackets, and their order, are those of the line that makes the value | T |
| O2 | The splits in brackets are those of the line that makes the value. If the axis is whole there, a device may cut its own copy and read only a piece. An axis that is already split can be neither cut further nor read as whole, except that loops may cut the piece of a device further: `/core` is read as `/(core·i)` | T |
| O3 | A partial sum is read only by `all_reduce`, `switch_reduce`, `send` and `copy`, and by an instruction that says `linear` of the operand (1.5; for `all_gather`, see 6.11) | T |
| O4 | A value with owners is read only by those owners | T |

### 3.3 Compute instructions: input state → output state

The input state is the split written in the brackets, i.e. after cutting. An axis that both inputs have must have the same size and split in both, and no digit may split different axes in the two. Otherwise the pieces do not match and cannot be used together (OP1, LK1, UD1). For example, with 4 cells of `b` on 2 chips, `lookup T[v, b/chip], i[b] axis=v` would need the ids of 4 cells and the table for 2. An axis that `lookup` looks up is gone from the result, so ids that have an axis of this name need a `rename` before (LK1).

**Three rules for axes.** Most instructions need nothing else. A rule says what happens to an axis that is split over devices:

| Rule of the axis | If a digit d splits it | Example |
|---|---|---|
| `keep` | every piece is computed alone, and the result has the same `/d` | all axes of `add` |
| `sum` | the axis is not in the result, and `/d` becomes `+d` | the contract axes of `matmul` |
| `whole` | not allowed, and neither is padding | the axis `over` of `softmax` |

**The standard instructions** that follow from these rules, written as a file would define them (1.5). Axes without a rule (`*`) are kept:

```
op matmul a{*, contract...}, b{*, contract...} → {*} sum contract, linear a, linear b
op mul a{*}, b{*} → {*} linear a, linear b
op add a{*}, b{*} → {*} linear (a, b)
op sub a{*}, b{*} → {*} linear (a, b)
op div a{*}, b{*} → {*} linear a
op reciprocal x{*} → {*}
op scale x{*} by=decimal → {*} linear x
op offset x{*} by=decimal → {*}
op maximum a{*}, b{*} → {*}
op minimum a{*}, b{*} → {*}
op clamp_min x{*} by=decimal → {*}
op clamp_max x{*} by=decimal → {*}
op sqrt x{*} → {*}
op silu x{*} → {*}
op exp x{*} → {*}
op log x{*} → {*}
op erf x{*} → {*}
op cos x{*} → {*}
op sin x{*} → {*}
op softmax x{*, over} → {*, over} whole over
op rmsnorm x{*, over} eps=decimal → {*, over} whole over
op amax x{*, over} → {*} whole over
op topk x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over
op sum x{*, over} → {*} sum over, linear x
op sumsq x{*, over} → {*} sum over
op rotate_half x{*, axis} → {*, axis} whole axis
op convert x{*} → {*}
op select x{*, axis} index=number → {*} whole axis
```

They are checked like the ones that a file defines, and with the same rules. A violation says which instruction it is.

| Rule | Content | Class |
|---|---|---|
| OP1 | The axes that the attributes name are in the inputs that the definition gives them. A list names each axis only once: `contract=h,h` is refused. A `whole` axis is neither split nor padded. Axes in several inputs have the same size and split. A new axis has a name that no input has, and is not longer than the one it replaces | T |
| OP2 | Every result has the axes of the first input, then the new ones of the next, without those that the definition leaves out. Splits and partial sums are those that `keep` and `sum` give. All results have the same owners (O4) | T |
| PM3 | The axis of `rotate_half` has an even size | T |
| SL1 | The `index` of `select`, counted from 0, is smaller than the size of the axis | T |

The definition cannot say these things: PM3 and SL1; that `sqrt` refuses whole numbers (DT5); that the line says the element type of a `convert`, and that `select` keeps any element type (3.8).

**Instructions with rules of their own.** An `op` line cannot say everything about these:

| Instruction | Input condition | Output | Rules | Class |
|---|---|---|---|---|
| load X | — | named like the input; no `+` or `after`; the device's own piece is given by `/d` in the output type. An axis that is split can be padded there (below) | LD1 LD2 | T |
| load X[…] | the axes of the whole input, each once. An entry k of an axis with n cells is less than n; for the name of a loop, this holds in every round | as for `load X`, with any name. The axes are those without an entry, in the order of the input (1.1) | LD2 LD4 | T |
| every load of X | all lines give the whole input the same axes in the same order, with the same sizes, without padding, and the same element type. A line without brackets gives it the axes of its output; for how they are split each line speaks for itself. An input with the name of a round, `X@l`, is not compared | — | LD5 | T |
| rename a→b | a exists, b does not | only the name changes | RN1 RN2 | T |
| unflatten a→b:m,c:n,… | a exists, b, c, … (at least two) do not; the size of a is m·n·…. With padding, a is `k▹p` and p is a multiple of the cells that belong to one b, where b is the first new axis with more than one cell | b, c, … take the place of a. b gets the padding. The digits of a are shared out in their order: first to b, then to c, …; the line says which has which (L11) | UF1 UF2 | T |
| flatten a,b,…→c | a, b, … (at least two) exist, c does not. Only the first of them that has more than one cell may be padded | c takes the place of a. Its size is the product, with the padding at the end, and its digits are those of a, then those of b, … (L11) | FL1 FL2 | T |
| cut a→b:n from=k | a exists, b does not; a is neither split nor padded, and has the cells k to k + n − 1, counted from 0; n is at least 1 | b, with n cells, takes the place of a | CT1 CT2 | T |
| join a,b,…→c | two or more values, and for each one the name of an axis of it; the names can be the same. These axes are neither split nor padded. No value has c. All other axes are in all values, with the same size and split; their order can differ | the axes of the first value, with c in the place of a. The size of c is the sum | JN1 JN2 | T |
| lookup axis=a | a is an axis of the table and not of the ids; an axis that both have has the same size and split in both; the element type of the ids is one of whole numbers | axes = axes of ids, then the remaining axes of the table. **A digit d that splits a becomes `+d`** (a device contributes 0 for rows it does not hold); other splits are kept; the padding of a disappears | LK1 LK2 LK3 | T |
| update axis=a | a is an axis of the table, and neither of the ids nor of x. x has the axes of the ids and the remaining axes of the table; an axis that several have has the same size and split in all of them. An axis that only the ids and x have is not split; the element type of the ids is one of whole numbers | the type of the table. **A digit that splits a stays**: a device writes the rows that it holds, and so it has to know all ids and all of x along their own axes | UD1 UD2 UD3 | T |
| causal_inf s, pos, t; causal_zero s, pos, t | as for `op causal_inf s{*}, pos{*}, t{*} → {*}` and `op causal_zero s{*}, pos{*}, t{*} → {*} linear s`. The element types of pos and t are ones of whole numbers. That of s is none of these in `causal_inf`, because they have no −∞ | as for these lines, with the element type of s | OP1 OP2 DT5 | T |
| position axis=a | — | an `i32` with only the axis a, and no `+`. How a is split and padded is what the output type says, as for `load` | PO1 | T |
| rmsnorm_apply x, ss over=a eps= | type of ss = x without a; ss has no `+` (O3) | same as x | RA1 RA2 | T |
| pad axis=a n→m, or ..n→×k (1.6) | a has size n, or the bound n, and is neither split nor padded; no `+` | a becomes `n▹m`, or `..n▹×k`. The padded axis may become split on this line; whole axes that are not padded stay whole | PD1 PD2 PD5 | T |
| padding, in every type and in `pad` | the cells are 0, the identity of the sum. Nothing is written for it, and a text with a number, such as `18{1}` or `value=1`, cannot be read | — | PD3 | T |
| trim axis=a | a is padded and not split | the `▹` of a disappears | TR1 TR2 | T |

A split axis is normalised with `sumsq`, then `all_reduce`, then `rmsnorm_apply`.

#### What a backend must compute

The rules above do not need to know this. Axes are matched by name. An operand that does not have an axis has the same value everywhere along it.

| Instruction | A cell of the result |
|---|---|
| matmul | the sum of a · b over the contract axes |
| mul, add, sub, div | a · b, a + b, a − b, a / b |
| reciprocal | 1 / x, which is 0 for an infinite x, and infinite for 0, both with the sign of x |
| scale by=c, offset by=c | x · c, x + c |
| maximum, minimum | the larger and the smaller one of a and b. NaN if one of them is NaN. −0 is smaller than 0 |
| clamp_min by=c, clamp_max by=c | the same of x and c: `clamp_min` gives at least c, and `clamp_max` at most c |
| sqrt | √x, which is NaN for x < 0 |
| silu | x / (1 + exp(−x)) |
| log | the natural logarithm of x, which is −∞ for 0 and −0, and NaN for x < 0. The last digit of an `f64` can differ between backends |
| erf | the error function of x, 2/√π · ∫ exp(−t²) dt from 0 to x, which is −1 and 1 for −∞ and ∞. The last digit of an `f64` can differ between backends |
| exp, cos, sin | eˣ, and the cosine and sine of x in radians. The last digit of an `f64` can differ between backends |
| softmax over=a | exp(x − m) / Σ exp(x − m), where m is the largest x along a, and Σ is along a |
| causal_inf s, pos, t; causal_zero s, pos, t | s if t ≤ pos, and otherwise −∞ or 0. With `position` of the axes tok and t, a tok sees only the t up to itself |
| position axis=a | the number of the cell along a, counted from 0 **in the whole value**: with 8 cells on 2 devices, the second one has 4, 5, 6 and 7 |
| rmsnorm over=a eps=e | x / √(mean of x² along a + e) |
| amax over=a | the largest x along a, as `maximum` compares: NaN if one of them is NaN, and −∞ if there are none |
| topk over=a k=b:n | the n largest x along a, the largest first, and their numbers along a, from 0. NaN counts as the largest, 0 is above −0, and of equal cells the one with the lower number comes first |
| sum over=a | Σ x along a |
| sumsq over=a | Σ x² along a |
| rmsnorm_apply over=a eps=e | x / √(ss / n + e), where n is the size of the whole a in the type of x, without padding |
| rotate_half axis=a | with a cut into halves (p, q): (−q, p) (see 6.8) |
| convert | x |
| rename, pad, trim | x; what `pad` adds is 0 |
| unflatten a→b:m,c:n and flatten b,c→a | x. The first axis of the several counts most: cell i of a is cell i div n of b and i mod n of c |
| select axis=a index=k | x at entry k of a. Every second entry of a is `unflatten` into b:n,c:2 and then `select axis=c index=0` |
| cut a→b:n from=k | cell i of b is cell k + i of a. Cells that no `cut` takes are not used, and that is no mistake |
| join a,b,…→c | the cells of the first value along a, then those of the second one along b, and so on, in the order of the line |
| lookup axis=a | the row of the table whose number along a is the id, counted from 0 in the whole table; 0 if this device does not hold the row |
| update axis=a | the table, but the row whose number along a is an id has the cells of x that belong to this id. It is a new value: the table that was read does not change |

- **eps** keeps a line of zeros from being divided by 0. With `eps=0`, the result of such a line is NaN. The two halves of a divided `rmsnorm` compute the same only if `rmsnorm_apply` has the `eps` of the `rmsnorm`. No rule can check that, because the text does not say what a `rmsnorm_apply` comes from; `moonlet same` with two systems can show it.
- **Element types.** Everything is computed in `f64`, and each result is then rounded once to its element type, to the nearest number that the type has; of two that are equally near, the one whose last digit is even. What is too large becomes infinite. A whole-number type is not rounded to: a result with a fraction, or outside of its range, stops the run. `moonlet run` holds every number as an `f64`, so an `i64` of 2⁵³ or more stops it too.
- **Numbers on a line.** There is one form for each: x / 2 is `scale` with `by=0.5`, and x − 1 is `offset` with `by=-1`. The larger one of x and a number is `clamp_min`, the smaller one `clamp_max`. So x / 3 is x times the `f64` that is nearest to 1/3, which can differ from the quotient in the last digit of an `f64`. A division by 0 gives an infinity or NaN and does not stop the run.
- **Why two instructions fill cells.** −∞ before a `softmax` or an `amax` and 0 before a sum leave the cells out. A partial sum can be filled with 0, but −∞ of several devices would be added to what the others have. A `softmax` over nothing but −∞ gives NaN, and an `amax` −∞.
- **An id** must be an integer and the number of an actual row, not of a padded one. The ids of an `update` must differ, or it would not be clear which cells of x stay; along an axis that the table has too, only those at the same place. Nothing else is checked by looking at values.
- **Padded cells** of a result are the 0 that its type says, also where the formula gives something else for 0, as `add` and `softmax` can, and all other cells are what they would be without padding. This is a duty of every backend, because later instructions rely on it. `moonlet run` and executables leave padded cells out of the computation. No run looks at the values to check it; `moonlet_runtime::check_rules` tests a backend with small values (1.5).

PD3 asks for 0 everywhere because it is the only number that a sum keeps. `all_reduce` adds the padded cells of all parts, and 1 on each of two devices would become 2 (6.5). So an element type without a 0 cannot have padding: `moonlet run` refuses it before it starts.

### 3.4 Communication instructions

The digits of level L are those named `L` or `L.a`, `L.b` and so on.

| Instruction | Input condition | Output | Rules | Class |
|---|---|---|---|---|
| all_reduce, switch_reduce over L | `+` contains a digit of L; op=sum | **all `+` of L become replicated** (`+chip` → `^chip`), the rest is kept | AR1 AR2 AR3 | T |
| all_reduce, stage `L[{…}{…}]` | as above | values between stages keep `+`, the last stage resolves it. A value between stages is read by the next stage and by nothing else. A stage lists each device once. After all stages, every device listed has contributed exactly once; all these devices have added in the same order (see below). If only some digits of L are `+`, L9 says this instead | AR4 AR5 | T |
| all_reduce, switch_reduce order | a list that has every place of the group once, or `any`; the first group of a stage is in number order | — | AR6 | L |
| all_gather over L, axis=a | a is split over L, and those digits are the **last** (least significant) ones in the parentheses | the digits of L disappear from a, the rest is kept (also `+` of other levels) | AG1 AG2 AG3 | T |
| all_gather order | contains each of 0 … n−1 once, and the device order[k] of the group is the one that holds piece k (section 2) | — | AG4 AG5 | T |
| all_to_all over L, from=a to=b | a is split over L, and those digits are the last ones in the parentheses; b is another axis of the value | the digits of L disappear from a and become the last ones of b, in the same order; the rest is kept (also `+` of other levels, and padding) | AA1 AA2 AA3 | T |
| all_to_all order | contains each of 0 … n−1 once, and the device order[k] of the group is the one that holds piece k of a before, and gets piece k of b | — | AA4 AA5 | T |
| send group=d from=i to=j | the owner of the input is `@d:i`; i ≠ j | only the owner changes, to `@d:j`. With several digits, field by field | SD1 SD2 SD3 | T |

**The order of a sum** (AR5, AR6, L9). `(a + b) + c` and `a + (b + c)` can differ in the last digits, so `order=` says how a group adds what its devices have. A number is a place in the group: devices count in the order of their numbers, and in a stage in the order in which `{…}` lists them.

| Written | Sum |
|---|---|
| `order=[0 1 2 3]` | ((0 + 1) + 2) + 3 |
| `order=[[0 1] [2 3]]` | (0 + 1) + (2 + 3) |
| `order=any` | in any order, which can be another one for every cell. All devices of the group get the same bits, and nothing more is promised |

- **Rounding.** With a list, the sum is made in `f64` and rounded once at the end (3.8). What cannot do that can only have `any`.
- **Always written.** Without `order=`, the line is an error that says what to add. The compiler writes `[0 1 …]`.
- **One sum has one text.** `a + b` and `b + a` have the same bits (those of a NaN do not count). Of two summands, the one with more brackets inside one another comes first, else the one with the smallest number, and brackets that say nothing are left out. So `[1 0 2]` and `[[0 1] 2]` are `[0 1 2]`, and `[0 1 [2 3]]` is `[[0 1] [2 3]]`. Other forms can be read and are printed in this one. In a stage, the first group lists its devices in number order (AR6).
- **Groups in a stage** all have the same order. A device that is alone in a group adds nothing. Groups of different sizes need lines of their own, or `any`.
- **Copies.** Devices that make copies of one sum in different groups must add the same shares in the same order, after all stages. After `chip[{0 5}{1 2}{3 4}]`, `chip[{0 1 3}{5 2 4}]` with `order=[0 1 2]` is right: all add (0 + 5) + (1 + 2) first and then 3 + 4. `chip[{0 1 3}{2 4 5}]` is not. If `any` leaves it open whether copies have the same bits, that is noted: three or more devices in a group, and copies in different groups.
- **Whole numbers** have the same sum in every order, so AR5, L9 and the note do not ask this of them.

`all_gather` has an `order=` too. There it says which piece comes where, so another order gives another value. Here it changes only the last digits.

`order[k]` is the number, within the group, of the device that contributed piece k. The group are the devices that differ only in the digits that are gathered, counted in the order of their device numbers, so by these digits in the order of the `split` line. The pieces are numbered by the same digits in the order written in the type. So a single digit always has number order, and so have several digits that the type has in the order of the `split` line. With `split chip = chip.a:3 × chip.b:2`, gathering `/(chip.b·chip.a)` needs `order=[0 2 4 1 3 5]`: piece 1 is on chip 2. Places count and not values: two pieces that hold only padding cannot be exchanged either.

**Another axis** (AA1 – AA5). `all_to_all` divides a value along another axis than before. It is `all_gather` along `from` and then cutting `to`, but a device receives only what it keeps:

```
nvswitch:aa1: all_to_all a group=chip from=tok to=h order=[0 1] → b : {tok:8, h:4/chip} f32
```

The value is the same before and after. Its `order=` is that of `all_gather`, once for the pieces of `from` and once for those of `to`. An axis that is divided over several levels needs one line for each level, the least significant digits first.

A communication instruction waits for its whole group. Therefore F8 only asks that earlier instructions **on this device** have finished. That `send` waits for both sides in the same way is provisional (6.10).

### 3.5 Rules that need the topology

| Rule | Content | Needs |
|---|---|---|
| L1 | Names of digits and groups are levels of the topology. A digit in `/` and `+` can also be a loop that the line is in (LP2) | level names |
| L2 | The (padded) size divides by the product of the counts in the split. The count of a loop is its number of rounds. With an upper bound, only a padded axis can be split, and k of `▹×k` divides by that product | level counts |
| L3 | The padded size is the **smallest** multiple of that product that fits. With an upper bound: k of `▹×k` is that product. If loops split the axis too, no loop has more rounds than the actual cells need instead: see below. Judged at a `pad`, for the axis that it pads, and at a `load`, for every axis; there, an axis that is not split has no padding. After an `all_gather` over an inner level the rest of the digits keep the padding, `v:7▹12/(node·chip)` → `v:7▹12/node` | level counts |
| L4 | Owner numbers, from and to are below the count | level counts |
| L5 | The instruction is in the right binary: compute in the leaf, communication in the link of its group, `send` in the link of the first digit where from and to differ, `switch_reduce` in a switch that joins the level. Another link can take the place of that of the level if it joins the same devices: see below | levels ↔ links and switches |
| L6 | The length of order is the number of devices in the group | level counts |
| L7 | The groups of a stage contain all devices of the level | level counts |
| L8 | `+` of inner levels is reduced first | nesting of levels |
| L9 | Stages over a level of which only some digits are `+`: devices that differ only in the other digits hold the same part of the sum. After all stages, every device that holds the value has each part exactly once, and all have added in the same order (3.4) | level counts, `split` line |
| L10 | **A note, not a violation.** The links of the binary of a stage join the devices of each of its groups without going through another device. If not, what the group sends passes other devices, which must forward it | the links |
| L11 | In `unflatten` and `flatten`, every device has **one run** of the cells of the single axis: of the several axes, in the order of the line, each one before the last split one is split into single cells | level counts |
| L12 | `group=` names exactly the digits of the level that are `+` in the input (all_reduce, switch_reduce) or that split the axis (all_gather, all_to_all), and the level itself if these are all of its digits. Not for stages | `split` line |

For L5, another link can take the place of that of the level if links of this one kind join the devices that communicate, each group among itself, without going through another device, as in L10. For a `send` these are the device that sends and the one that receives. Take `level node = chip × 4  pcie bw=64` and `edge chip[0] — chip[1]  nvlink bw=900`. Then `nvlink:sd1: send x group=chip from=0 to=1` is right, and `from=0 to=2` is not. An `all_gather` over `group=chip` can be in `nvlink` only if this joins all four chips, as in a ring 0 — 1 — 2 — 3 — 0. Groups without the value do not count. If groups differ in size (`level node[1] = …`), only the link of the level is right.

For L11, take `hidden:8` and `head:4, hd:2`. `/chip` with 2 or 4 chips splits `head`. With `/(node·chip)` for 4 nodes of 2 chips, `node` splits `head` into single cells and `chip` splits `hd`. One level of 8 chips would have to split both, which a digit cannot (N1). If only `hd` is split, a device has cells 0, 2, 4 and 6, which is no run, so `flatten` is refused.

For L3 with loops, a round can have any length, so 250 cells in 4 rounds can be padded to 256 (rounds of 64 cells) or to 252. Go through the loops in the split, from left to right, and leave out the levels. A round of the first loop has padded size ÷ its count cells, and one of every later loop has the cells of a round of the loop before it ÷ its own count. For each of them, (count − 1) · the cells of its round must be less than the actual size. So `tok:100▹128/(core·i)` is right with 2 rounds, whatever the number of cores: one round has 64 cells. `tok:100▹192/(core·i)` with 3 rounds is not, because 2 rounds have 128 cells. A device can still have a round of only padding, as a device can have only padding without loops. In a nested loop, the last round of the outer loop can leave rounds of the inner one empty.

For L9, take 8 chips as `chip.a:4 × chip.b:2` and a value with `+chip.a ^chip.b`. Chips 0 and 1 hold the same part, so `chip[{0 2 4 6}{1 3 5 7}]` is right and `chip[{0 1 2 3 4 5 6 7}]` gives twice the sum. Without stages, `group=chip.a` means the first of these.

One limit: for **stages** (`group=chip[{…}]`), L5 only checks that the binary is some link kind of the topology. Which link belongs to which stage depends on bandwidths and is decided by whatever generated the program; the text does not say. If groups differ in size (`level node[1] = …`), the count is the one of the `level` line that is not overridden.

### 3.6 Rules for the `split` and `return` lines

| Rule | Content | Class |
|---|---|---|
| RT3 | Some instruction makes each value named by `return`, and none is named twice | T |
| RT4 | None of these values is a partial sum. No device has the sum, so an `all_reduce` must come first. They can be split: then every device returns its own piece. Padded cells are noted (6.2) | T |
| SP1 | The level of a `split` line exists in the topology, each level has at most one line, and the product of the counts is the count of the level (provisional, 1.3) | L |

Topology lines that do not fit together (a missing level or element) are a read error, not a rule violation.

### 3.7 Rules for several programs (provisional)

The other rules apply to each program, with its own levels and devices. In a named program GR4 takes the place of L5 for compute instructions, and F8 counts only the `after` of its own program.

| Rule | Content |
|---|---|
| GR1 | If there are several programs, each has a name, and no two have the same |
| GR2 | The kind after `on` is a kind of device, and all devices named there exist |
| GR3 | A device is in one program at most |
| GR4 | Compute instructions are in the kind of device of their program |
| GR5 | Only the `after` of a `move` names an instruction of another program, and only of the one in `from` |
| GR6 | `after` forms no cycle through several programs |
| MV1 | `from` is another program that makes the value. **It has one device** |
| MV2 | Input and output of a `move` have the same axes, order of axes, sizes and padding |
| MV3 | Neither has a `+` |
| MV4 | The binary is a link kind on the widest path from the sender to one of the receivers, and there is such a path |
| MV5 | No communication between devices of an added kind |

The F8 of a `move` is about the sender: the instruction that makes the value must be named in `after`, or be an ancestor of one that is.

**Refused because it is not supported yet**, always with a violation and never silently: a `move` from a program on several devices (MV1), communication between devices of an added kind (MV5), `return` in several programs (RT3), `split` lines in a named program (SP1), and devices in groups that an overridden `level` line or an `insert` without a link makes (GR2). There is no way to write that a program runs repeatedly, or that two programs overlap in time.

### 3.8 Element types

The *element type* says how the cells of a value are stored: `x : {tok:8, hidden:4096} bf16`. It stands after the axes and before the marks: `{tok:8, ffn:16} bf16 +chip`. It is always written.

| Name | Bytes of a cell | |
|---|---:|---|
| `f64` `f32` `f16` | 8, 4, 2 | binary floating point of IEEE 754 |
| `bf16` | 2 | the sign, the exponent of an `f32`, and 7 bits of the fraction |
| `i64` `i32` | 8, 4 | whole numbers with a sign |

A program in Rust can add others (`moonlet::DType`), without a change in this crate. Each says its name, its bytes for a number of cells, and what the rules below ask:

- **Its group**: how many neighbouring cells share a scale. If it is more than one, the type names their axis in parentheses. With a type `nvfp4` whose groups have 16 cells, that is `W : {hidden:4096, ffn:16384/chip} nvfp4(hidden)`.
- **Whether values can be added** cell by cell. If cells share a scale, they cannot.
- **Whether all cells of a value share a scale.**

| Rule | Content | Class |
|---|---|---|
| DT1 | Every type has an element type, and it is a known one | T |
| DT2 | An element type with groups names an axis of the value, and any other names none | T |
| DT3 | The piece of the axis with the groups on one device, also one that is cut where it is read, is a multiple of the group. The axis need not be split for this rule: a group is never incomplete. Padded cells count | L |
| DT4 | A partial sum (`+`) has an element type whose values can be added | T |
| DT5 | The element type of a result is the one below | T |
| DT6 | `convert` to an element type with a scale for all cells reads a value that is not split, and does not cut it. Devices that convert only a piece would each choose their own scale | T |

**The element type of a result** (DT5). Only `convert` changes it, so no conversion is hidden:

| Instruction | Element type of the result |
|---|---|
| load | what the line says |
| convert | what the line says. Its operand can have any |
| position | `i32` |
| causal_inf, causal_zero | that of s |
| rename, select, pad, trim, all communication, move | that of the input. `rename` of the axis with the groups renames it there too |
| unflatten, flatten | that of the input. If the groups are along an axis that is taken apart or put together, they are along the one that counts least afterwards, and that must hold whole groups (DT3) |
| cut | that of the input. If the groups are along the axis that is cut, they are along the new one, and the first cell is the first of a group (DT3) |
| join | that of all operands, which must be the same, also if its values cannot be added. Groups along the axes that are joined are along the new one. A type with a scale for all cells is refused, because the operands can have different scales |
| lookup, update | as for the others below, but the ids do not count |
| those of 1.5, for a result with an element type in the definition | that one |
| sqrt, reciprocal | that of the input, which cannot be one of whole numbers: the result need not be whole |
| all others | that of the operands whose values can be added; they must all have the same one. If there is no such operand, what the line says, which must be one whose values can be added |

So a `matmul` of a `bf16` and an `nvfp4` gives `bf16`, and one of two `nvfp4` gives what its line says, for example `bf16`.

**Rounding.** An instruction that is divided can round once more than the undivided one: every partial sum has an element type, so it is rounded, and `all_reduce` adds the rounded sums in `f64` and rounds the whole. The two results can differ in their last digits, with `f64` as with `bf16`.

### 3.9 Loops (provisional)

The lines of a body are checked once, whatever the number of rounds, because no rule depends on which round it is. All other rules apply to them too. F3 and F4 count the names around the body as well, and F8 holds for a loop line if it waits for what its body reads from outside.

| Rule | Content |
|---|---|
| LP1 | The name of a loop is not a number, and differs from those of the levels, of the memories and of the loops around it. There is at least one round |
| LP2 | `@l`, `/l`, `+l`, `=l` in a `load`, and what the body of a loop makes or the loop carries, appear only inside of that loop. The name of a loop is not in `^`, `@` or `group` |
| LP3 | A result that the loop i does not carry has the type of the yielded value without `/i` and `+i`, and its memory; the yielded value has at least one of them. `/i` is the last digit of its axis. A loop whose name splits something begins at 0 |
| LP4 | For each value that a loop carries, the first value, the yielded one and the result have the same axes, sizes, padding, splits, partial sums, element type and memory. The owners of the yielded value and the result are the same; the first value can be on more devices |
| LP5 | Everything in a body has the owner of the result of the loop. There is no `send` and no `move` in it |
| LP6 | `after` in a body names only lines of that body, and `after` outside of it none of them |
| LP7 | What the rounds of i take pieces of is the same value in all of them: a line does not cut with `/i` what the loop i carries, an input named with `@i` or read with `=i`, or what is computed from these or from pieces, and the result of a `load` or `pad` that reads such a value is no piece `/i`. A line can read them whole, also together with pieces |
| LP8 | A loop has `ahead` only if its rounds make pieces or parts of a sum, and something in it communicates. The number is at least 1 and smaller than that of the rounds |

**Refused because it is not known:** a value between two stages of a sum that a loop carries (AR4).

**What is executed today.** A loop over layers is not executed as one. `moonlet split` and `moonlet-cost` first write every round out as lines of its own; `moonlet::unroll` does it. `@l` becomes the number of the round, and what the last round yields gets the name of the result. The lines after a loop may then wait for less than the whole loop. It is an error if two lines or values would have the same name, because a name in a body has no `@l`, or if there would be more than 100000 instructions. `moonlet compile --loops` writes files with loops.

A loop that goes through pieces cannot be written out so. `moonlet split` leaves it as it is, with all that is inside of it (`SystemFile::unroll_layers`): it is one instruction of a device program, with its body. Then `moonlet run`, and `moonlet same` with two systems, do the lines of the body once for every round. `moonlet build` and `moonlet-cost` refuse it.

### 3.10 Memory (provisional)

A topology can say which memories a device has (1.2). A type that ends with `in scratch` is that of a value in the memory `scratch`; every other value is in the default memory. `copy` brings a value from one memory into another, and changes nothing else:

```
  core:cp1: copy x[tok, h/core] → x.s : {tok:64, h:512/core} f32 in scratch  after(core:ld1)
```

| Rule | Content | Class |
|---|---|---|
| ME1 | `in` names a memory of the topology that the program fills, and not the default one | L |
| ME2 | Only `copy`, `pad` and `trim` have values in two memories, which `from` joins directly, or an instruction whose `compute` line names several. The output of `copy` is in another memory than its input. Its axes, sizes, padding, partial sums and element type are those of the input; like any operand, the input can be cut (O2) | L |
| ME3 | An instruction with a `compute` line reads and writes only values in the memories of that line | L |
| ME4 | The values that are in a memory at one moment are not larger than the memory (below) | L |
| ME5 | `load`, communication, `move` and `return` read and write only values in the default memory | L |

A value that a loop carries stays in one memory (LP4).

**What ME4 counts.** The lines are counted *as they are done*: first the loops over layers are written out as `moonlet split` does it (3.9), and the lines are taken in canonical order (1.2). A loop that is left goes through pieces. Its lines are done round by round, all lines of a round before the next one, unless it has `ahead` (see the end). If the loops over layers cannot be written out, because two lines would have one name or there would be too many, every loop is gone through round by round.

1. **When.** A value is there from the line that makes it to the last line that reads it, both included. If no line reads it, it is there during the line that makes it. The values of `return` are there until the last line. So the inputs and the results of a line are there together.
2. **How much.** On one device, the cells of a piece are, for each axis, the size divided by the product of the counts of the digits in its split, rounded up. The size is the padded one if there is padding. An upper bound counts as the size, for `▹×k` rounded up to a multiple of k. The bytes are those that the element type needs for so many cells (3.8), rounded up to a multiple of `align`. A kind of memory that a program adds can say otherwise.
3. **Cut operands.** If an operand is written with another split than its value has, the line reads only a part. This part is counted once more, during this line: as a piece with the split of the operand, in the memory of the value, on the devices that get the first result. Each such operand counts.
4. **Which devices.** A value with owners is only on these, and any other value is on every device. If a memory is `of` a level, the bytes on all devices that share it are added. Memories with the same name are counted one by one, and each must be large enough.
5. **Nothing is shared.** Every value counts by itself, also if a backend could keep two of them in one place, such as the input and the result of a `rename`.

The bytes needed are the most at any line. The rule is broken if they are more than the size.

For a loop that is gone through round by round, "the last line that reads it" of rule 1 means the following. The loop line and `yield` are no lines of their own.

- **What it puts together.** A result that the loop does not carry is there from the first line of the first round, with all its cells.
- **What is yielded** is there until the last line of its round, also if no line reads it. So a piece counts in addition to the result that it becomes a part of. A backend can write it there directly, but it does not have to.
- **What it carries.** The name stands for the first value in the first round, and in every other one for what the round before yielded. These are read like any other value, and no copy is made. The result is what the last round yielded.
- **What is around it.** A value from outside that the body reads by its name is there until the last line of the last round. The first value of what a loop carries is not, unless the body also reads it by its own name.
- **Everything else** is gone after the last line of its round that reads it, and every round makes it anew.
- **Loops inside of a round** are lines of that round, and the same holds for them. For rule 2, the count of a digit that is a loop is its number of rounds.

For example, with 2 rounds, `r` of 64 cells and `p` of 32, the memory has `x` (64), `r` (64), the cut part of `x` (32) and `p` (32):

```
  core:lp1: loop i:2 → r : {h:64} f32 ^  after(core:ld1)
    core:e1: silu x[h/i] → p : {h:64/i} f32 ^
    yield p
```

**With `ahead`** (1.7), the rounds are counted in the order of their turns. For the default memory, everything counts that a device can have while it computes a line, however long the communication takes: a value is there unless all lines that read it are surely over, or the line that makes it surely begins later. What is yielded is there until the end of its round. Values in the other memories are made and read only by lines that compute (ME5). These are done one after the other, so nothing else has to be counted: if no value there is read again after communication, a small memory holds one round, as without `ahead`.

A program that does more than 1000000 lines with all rounds is not counted, which breaks ME4 if the topology has memory lines.

**What ME4 does not say.** Only values are counted, not what an instruction needs for itself while it computes. Free places can also be too small one by one. So a program that breaks ME4 does not fit, but one that keeps it may still not. A backend decides the places before it starts, and stops if there are none. Nothing is counted for a memory that the hardware fills.

`moonlet check --memory` prints for each memory the bytes needed, the first line that needs them, and what is there. It also notes when one device needs more than its part of a memory in which all values together fit. A program that breaks another rule is not counted.

**What is executed today.** `moonlet split` carries values that are `in` a memory. On the CPU, `moonlet run`, `moonlet build`, and `moonlet same` with two systems imitate every memory with ordinary memory. The values are the right ones, but nothing keeps to the sizes, and times say nothing about such a device. They say so on the standard error, once and with the names. A device with memories of its own (`--device-program`) gets the names and refuses a program with one that it does not have. It also gets the sizes, and may use its part: the size divided by the number of devices that share the memory. A run stops if a value has no room, before it starts if the value alone is too large. So a program that keeps ME4 can still stop, if one device holds more than its part. `moonlet-cost` estimates a copy from the `bw=` between the two memories; that devices slow each other down in a memory that they share is not counted. `moonlet compile` leaves all values in the default memory. It stops if a `compute` line does not allow that, or if the values do not fit.

## 4. What can be judged, and by what

The [samples with a mistake](#7-sample-corpus-and-tools) each contain one:

| Class | Samples | What shows the mistake |
|---|---:|---|
| T | 81 | the program section alone |
| L | 13 | the program and the topology |
| V | 5 | only the computed values |
| U | 5 | not decided whether it is a mistake |

The samples were chosen by hand, so the proportions mean nothing. Two points matter:

- **Checking text is not a substitute for checking values.** The V samples use a different value or function of the same type: `mul` for `add`, `softmax` for `rmsnorm`, a missing `silu`, another value in a residual. The text is consistent, so no rule applies. Such mistakes show only when values are computed or when the program is compared with its source.
- **Checking values is not a substitute for checking text.** Some broken rules do not change the result, for example padding further than needed (L3) or reducing the outer level first (L8).

## 5. Why the topology is in the file

The program section alone does not contain the counts of the levels: from `{hidden:4/chip}` one cannot tell whether there are 2 or 4 chips. Without the topology section:

- L2, L3, L4, L6 and L7 could not be judged. The sample of L2 has exactly the same program as `valid/hidden-chip`. With 2 chips it is right; with 3, hidden 4 does not divide.
- The size of a piece, and the amount of communication, could not be computed.

The T rules of 3.1 – 3.4 do not need the counts, because states change only by the **names** of digits.

## 6. Open questions

Except for 1, 4, 5, 6 and 8, which have been decided and keep their numbers, these points are **undecided**: there is no rule, or there are several readings, or the rule has not been confirmed. Where the text says what the verifier does today, that is a description, not a decision. The samples of RT1, RT2 and LD3 are in `undecided.rs` (section 7).

1. **When must `^d` be written?** Decided: always, or a single `^` if all levels are the same (N1).
2. **Final values.** Decided: a returned value can be split, and is not a partial sum (RT4). May it be padded (RT2)? May there be instructions whose result nobody reads (RT1)? The verifier only notes both.
3. **Reading a piece of a value that was loaded whole.** This is right if the placement does not split the input (as in `x-hidden-chip`), and wrong if the placement splits a weight and every device still loads all of it. The two texts look the same; telling them apart needs the placement. The verifier notes it (LD3), unless only a loop cuts the value: then a device reads all of it, one piece after the other.
4. **Decided: multiplying or adding partial sums.** Allowed where it is arithmetically right, and the definition of the instruction says so with `linear` (1.5): a `+` value times a `^` value, and the sum of two values with the same `+`. All else is a violation of O3, such as adding a whole value to a partial sum.
5. **Decided: what is in padded cells.** Always 0, also in cells that `trim` or a table lookup throws away (3.3, PD3). So the number is not written, and a text with one cannot be read.
6. **Decided: `order` when an all_gather covers several digits of one level.** It must give every piece the place that the type gives it (3.4, AG5).
7. **The place of `chip.a` and `chip.b`.** The `split` line (1.3) is a proposal for writing it. That the letters follow the order of the line, that the first digit is the most significant, and that the product must equal the count of the level, are part of that proposal.
8. **Decided: the meaning of `rotate_half`.** It cuts the axis into halves (a, b) and produces (−b, a). An odd size is an error (3.3, PM3).
9. **Batch axes in matmul.** An axis that is in both inputs and is not contracted is accepted here. Whether every generator and executor must support it is undecided.
10. **Provisional rules.** These are implemented as described but have not been confirmed: owners and `send`, the notation of stages, the `order` field, `switch_reduce`, the order of digits in parentheses, the order in which digits are gathered, and cutting when reading.
11. **May all_gather read a partial sum?** O3 does not list it, but 3.4 says that all_gather keeps the `+` of other levels. The verifier follows 3.4 and accepts it. The same holds for all_to_all.
12. **Axes without a size, `{tok}`.** They appear in the output of a rename with a range condition. Whether they are allowed, and how N2 and L2 treat them, is undecided. The verifier notes them and skips the size rules.
13. **The same axis twice in one type.** No rule forbids `{tok:4, tok:4}`. The verifier only notes it.
14. **A send with several digits of which some have from = to**, such as `group=pod·node from=0·1 to=1·1`. Does the "i ≠ j" of SD3 apply to each field or to all together? The verifier reports a violation only if all fields are equal.

## 7. Sample corpus and tools

The samples are in `crates/moonlet/tests/`. The files are system files.

| What | Content |
|---|---|
| `corpus/valid/`, `corpus/valid.tsv` | 26 programs without mistakes; they cover all 41 core instructions |
| `mistakes/` | 104 programs with one mistake each, one file for each topic. A sample says which program of `corpus/valid/` it changes, what it changes, and the rule that this breaks. Class L is in `topology.rs`, V in `values.rs`, U in `undecided.rs`, and T in the others. One more in `topology.rs` is right and only gets a note (L10) |
| `mistakes/programs.rs` | 24 more, made from the files of `corpus/sections/`: at least one for each rule of 3.7 |
| `corpus/sections/` | 2 files with several programs (1.4), without mistakes |
| `mistakes/loops.rs` | 38 more, made from the files of `corpus/loops/`: at least one for each rule of 3.9 |
| `corpus/loops/` | 3 files with loops (1.7), without mistakes |
| `mistakes/memory.rs` | 21 more, made from the files of `corpus/memory/`: at least one for each rule of 3.10 |
| `corpus/memory/` | 2 files with values in several memories (3.10), without mistakes |
| `twins.rs` | Compares the standard instructions of 3.3 that need only the axis rules with `op` lines that say the same under other names, in all these files and in programs made at random. They are judged the same, except for the four things that 3.3 names |

These rules have no sample and are covered by unit tests instead: RN2 and RA2 (the output equals the input), and the rules of 3.8, with element types that the tests add. `mistakes/coverage.rs` checks that every other rule has a sample.

The tools:

```bash
moonlet compile <placement> -o <new system file>   # model, topology and placement → system file
moonlet check <file or folder> …              # apply all rules; also to a model, topology or placement
moonlet show <system file> [--device <number>]   # what each device does, as tables
moonlet show <system file> <instruction>      # why a line communicates
moonlet show <model, topology or placement>   # what it says, line by line
moonlet split <system file> -o <new folder>   # system file → device programs
moonlet build <system file or folder> -o <new folder>   # an executable for each device program
moonlet run <system file or folder> --inputs <folder> --results <new folder>   # run it on this computer
moonlet run <system file> --times --random <seed>   # how long each instruction takes on this computer
moonlet same <placement> <system file>        # does it compute what the model says?
moonlet same <system file> <changed system file> --random <seed>   # do the results of both look equal?
```

The pages of the [commands](docs/commands.md) have the details. For models and `compile`, see [models](docs/models.md) and [placements](docs/placements.md).

## 8. Device programs

The files that `moonlet split` writes, and what the tools do with them, are not rules of the IR. They are described with [`moonlet split`](docs/commands/split.md#the-folder).
