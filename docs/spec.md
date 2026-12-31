# Specification of Moonlet IR

This document defines the text of Moonlet IR, what a value means on each device, and the rules a program must follow. The rules can be checked without running the program.

- Every rule has a name (`F1`, `OP2`, …). The verifier reports these names, and the sample corpus (section 6) uses them.
- The IR is young and its format may change.

**What is not here.** The tools also read forms that may change or go away. They are in [Provisional parts](spec/provisional.md), with what they add to the grammar and the rules below:

- [one level used as several digits](spec/provisional.md#1-one-level-used-as-several-digits), the `split` line
- [several programs in one file](spec/provisional.md#2-several-programs-in-one-file), and `move`
- [instructions that a file defines](spec/provisional.md#3-instructions-that-a-file-defines), the `op` lines
- [loops](spec/provisional.md#4-loops)
- [several memories](spec/provisional.md#5-memory), and `copy`
- [open questions](spec/provisional.md#6-open-questions), and what is not confirmed yet
- [the files that tools write](spec/provisional.md#7-files-that-tools-write)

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
layer      = number                                         e.g. 3
type       = "{" [axis (", " axis)*] "}" " " element tail
element    = name ["(" name ")"]                            how a cell is stored (3.7), e.g. bf16
axis       = name [":" size ["▹" padded]] ["/" split]
           | name ":.." bound ["▹×" parts] ["/" split]              an upper bound (1.3), e.g. tok:..4096▹×8/chip
split      = digit  or  "(" digit ("·" digit)+ ")"          most significant digit first
digit      = level                                          e.g. node, chip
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
| leaf | `convert A[…]`: the same values in the element type that the result has (3.7) |
| leaf | `pad X axis=<axis> <actual>→<padded>`, with an upper bound `..<bound>→×<parts>` (1.3); `trim X axis=<axis>` |
| link | `all_reduce X group=<group> op=sum order=[0 1 …]`, or `order=any`; one stage within a level: `group=<level>[{0 1}{2 3}]` |
| link | `all_gather X group=<group> axis=<axis> order=[0 1 …]` |
| link | `all_to_all X group=<group> from=<axis> to=<axis> order=[0 1 …]` |
| link | `send X group=<digit>[·<digit>…] from=<k>[·<k>…] to=<k>[·<k>…]` |
| switch element | `switch_reduce X group=<group> op=sum order=[0 1 …]`, or `order=any` |

`<group>` says in what the devices differ that work together: `chip` for all of a level (L12).

Only compute instructions write operands with brackets, and a `load` that reads one entry of an input. Every other `load`, `pad`, `trim` and communication write just the name of the value.

**One entry of an input.** An input can have the weights of all layers, of which a device needs only its own:

```
chip:ld1: load w[layer:4=0, h] ← ext → w@0 : {h:8/chip} f64
```

- The brackets have the axes of the whole input in their order, each once. Those with `:<size>=<k>` have this size, and only entry k of them is read, counted from 0. There is at least one of these, in any place. The others are only named: the result says their sizes.
- The result does not have the axes with an entry. It has the others in the same order, and can have any name.
- What else the type says means the same as in a `load` without brackets: with `/chip` a device reads its own piece, `^` says that some read the same, and with `@node:0` only the devices of that node read anything.
- The input here is `w : {layer:4, h:8} f64`, and has to be given with exactly that shape, whichever entries are read. All lines that read `w` say the same about it. A device needs memory only for the cells that it reads.

**Decimals.** `eps=` and `by=` are numbers, each an `f64`. They are always written; without one, the line is an error that says what to add. `by=` can be negative (`by=-0.5`) or infinite (`by=inf`, `by=-inf`), and `eps=` cannot. An instruction that is `linear` (3.3), such as `scale`, needs finite numbers: of a partial sum, ∞ · 2 + ∞ · −1 is NaN, and ∞ · (2 − 1) is not. Zero has no sign. There is one canonical text: the shortest one that is read as the same `f64`, with an exponent (`1e-5`) or without (`0.5`), and without if both are equally long (`0.01`). Other forms, such as `0.00001`, `1E-5` and `1e-05`, can be read and are printed in the canonical one. A number that is too large for an `f64`, or so small that it would be read as 0, is an error.

**Outside the core form.** The following can be read and printed, but this document defines no state rules for them, and the verifier only notes them:

- `load X ← ext at=<digit>:<k>[,<digit>:<k>…]`: only the device at these coordinates reads the input.
- `scatter X group=<level> root=<k> axis=<axis> order=[…]` and `broadcast X group=<level> root=<k>`.
- `rename` with a range condition on the new axis: `rename A[…] {tok → t:tok ≤ <bound>}`, or `rename A[…] {tok → t:tok | <condition> ∧ …}` where a condition is `t ≤ <bound>` or `same <name>(tok, t)`. A bound is an axis (`tok`) or a table looked up by an axis (`slot[tok]`).
- An axis without a size (`{tok}`).

All core instructions but `topk` have one result.

Every other instruction name is an error, unless the program that reads the file has added it to its table (`moonlet::ops::Instructions`).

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
               "program" newline ("  " program line)* "  return " value (", " value)* newline
program line = binary ":" line                    e.g. nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : … after(chip:m1)

topology line (in this order; levels from the inside out):
  "level " name " device"
  "level " name " = " name " × " number "  " link ["  " shape]     a group
  "level " name "[" number "] = " name " × " number "  " link      only the group with this number is different
  "insert " name " = " name " × " number " in " name ["  " link]   a level between two others
  "element " binary "[" range (", " range)* "] " kind
  "edge " end " — " end "  " link ["  replace " level]
link         = kind [" bw=" bandwidth]                             in one direction
bandwidth    = number ["." digits]                                 GB/s, 10⁹ bytes per second; above 0
shape        = "ring" | "line" | "full"                            how the members are joined, without a switch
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
- A separate `.topo.moonlet` file has the same lines. People write it by hand, so spacing, line order, `#` comments and zeros at the end of a bandwidth (`1.250`) are free, and `×` and `—` can be typed as `x` and `--`, with a space on both sides. Inside a system file the canonical text above is required, without comments.
- Binaries without instructions are not written. The topology says which binaries exist: the element names, and the link kinds that remain after `replace`.
- `return` names the values that come out of the program, at least one: `return y, k.new, v.new`. The order is that of the text, and each keeps its name, so each can be found by it.

**Order of instructions.** Keep the order of lines within each binary, and compare only the first remaining instruction of every binary. Among those whose `after` instructions are all written, write one from **a binary other than the leaf first, then the smallest binary name**, and repeat. So whatever `after` names always comes earlier, and communication is written as soon as the value it reads is there. For execution, only `after` orders the lines. A runtime that computes while it communicates keeps the order within each binary. So where a line stands says what is hidden behind what, but never what a value is.

- If the order within a binary contradicts `after` so that every first instruction is blocked, an instruction that is not blocked is moved forward by the same rule. The canonical order is the result of running the procedure once more on that order.
- A cycle in `after` (F6) cannot be resolved, so the first instruction of the first binary by the same rule is simply written. An `after` that names a missing instruction (F5) is not waited for. The verifier reports both mistakes.

Reading is strict. A single space or line out of canonical form is an error (F1), so text that is read and printed again is the same byte for byte. The exceptions are decimals (1.1) and the order of a sum (3.4), of which other forms can be read. `moonlet check` reports such a line, with its canonical form.

### 1.3 Sizes that are known when the program starts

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
- **Refused, because it can be wrong for some n:** `rotate_half` over such an axis (PM3), `select` of an entry (SL1), a new axis in its place such as that of `topk`, `unflatten` (UF1), and an element type whose groups are along it (DT3). **Refused because it is not supported yet:** `flatten` (FL1), and `cut` and `join` along it (CT1, JN1).
- **What runs them:** `moonlet run`, and the executables of `moonlet build`. `moonlet same` with two systems and `moonlet run --times` refuse them so far.

## 2. What a state means

For every digit, i.e. for every level, a value is in one of four states.

| Written | Meaning |
|---|---|
| `axis/d` | concatenating the pieces of the group d along the axis gives the whole value |
| `+d` | the sum over the group d is the whole value (a partial sum) |
| `^d` | the value is the same for every d (replicated), bit for bit. `^` alone: for every digit of every level |
| `@d:k` | only the devices whose number on d is k hold the value (the owners) |

With `+a ^b`, devices that differ only in b hold the **same part** of the sum. It is not enough that the sum over a is right for every b.

The size of the piece on one device = padded size (or actual size, if not padded) ÷ the product of the counts of the digits in the split. The number of the piece is the mixed-radix number in the order written: with `/(node·chip)`, device (n, c) holds piece n·C + c; with `/(chip·node)`, piece c·N + n.

Padding `ffn:16▹18` means that the axis has 16 actual cells, extended to 18 with cells that hold 0. Padded cells are always 0, so no text says it (PD3).

A `load` can pad an axis that it splits. The input has only the actual cells. A device reads those of its own piece and has 0 in the rest:

```
chip:ld1: load W ← ext → W : {h:49▹50/chip, c:3} f32        2 chips: chip 0 reads the rows 0 to 24, chip 1 the rows 25 to 48 and adds one of zeros
```

An input that is loaded whole and then padded with `pad` means the same, but every device needs memory for all of it.

## 3. Rules

Classes: **T** can be judged from the program section alone. **L** needs the topology section too. **U** is undecided.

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
| N1 | In one value, every level is in exactly one of `/`, `+`, `^` and `@`, and only once. `^` alone says that all levels are the same, and is the only way to write that. | T, levels: L |
| N2 | Axes of the same name have the same actual size, or the same upper bound (1.3), everywhere, also in the brackets of a `load` | T |
| N3 | The padded size is larger than the actual size. With an upper bound: `▹×k` has a k of at least 2 | T |

### 3.2 Operands

| Rule | Content | Class |
|---|---|---|
| O1 | The axes in brackets, and their order, are those of the line that makes the value | T |
| O2 | The splits in brackets are those of the line that makes the value. If the axis is whole there, a device may cut its own copy and read only a piece. An axis that is already split can be neither cut further nor read as whole | T |
| O3 | A partial sum is read only by `all_reduce`, `switch_reduce` and `send`, and by an instruction that says `linear` of the operand (3.3; for `all_gather`, see 3.4) | T |
| O4 | A value with owners is read only by those owners | T |

### 3.3 Compute instructions: input state → output state

The input state is the split written in the brackets, i.e. after cutting. An axis that both inputs have must have the same size and split in both, and no digit may split different axes in the two. Otherwise the pieces do not match and cannot be used together (OP1, LK1, UD1). For example, with 4 cells of `b` on 2 chips, `lookup T[v, b/chip], i[b] axis=v` would need the ids of 4 cells and the table for 2. An axis that `lookup` looks up is gone from the result, so ids that have an axis of this name need a `rename` before (LK1).

**Three rules for axes.** Most instructions need nothing else. A rule says what happens to an axis that is split over devices:

| Rule of the axis | If a digit d splits it | Example |
|---|---|---|
| `keep` | every piece is computed alone, and the result has the same `/d` | all axes of `add` |
| `sum` | the axis is not in the result, and `/d` becomes `+d` | the contract axes of `matmul` |
| `whole` | not allowed, and neither is padding | the axis `over` of `softmax` |

**The standard instructions** that follow from these rules, with a line for each that says what happens to its axes. Axes without a rule (`*`) are kept:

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

How to read a line:

| Written | Means |
|---|---|
| `x{*, over}` | an operand, with its axes in braces. A name there is an attribute of the instruction, and its value is the axis: `over=expert`. `*` stands for all other axes |
| `contract...` | a list of axes, `contract=a,b` |
| `by=decimal`, `index=number` | a number that need not be whole (1.1), and one that is. They have no effect on types |
| `→ {*, k}, {*, k} i32` | the results. One can have an element type, here `i32`; the others follow the rule for all instructions that compute (3.7) |
| `whole over`, `sum over` | the rule of the axis |
| `k ≤ over` | the results have a new axis in the place of `over`. The instruction gives its name and size, `k=best:2`. The size is not larger than that of `over`, which must be whole |
| `linear a` | `a` can be a partial sum over a digit d, and the results are partial sums over d then. The other operands must be the same for all numbers of d: neither split by d nor partial over it |
| `linear (a, b)` | both together, and not one of them alone. Without `linear`, no operand can be a partial sum (O3) |

A violation says which instruction it is.

| Rule | Content | Class |
|---|---|---|
| OP1 | The axes that the attributes name are in the inputs that the definition gives them. A list names each axis only once: `contract=h,h` is refused. A `whole` axis is neither split nor padded. Axes in several inputs have the same size and split. A new axis has a name that no input has, and is not longer than the one it replaces | T |
| OP2 | Every result has the axes of the first input, then the new ones of the next, without those that the definition leaves out. Splits and partial sums are those that `keep` and `sum` give. All results have the same owners (O4) | T |
| PM3 | The axis of `rotate_half` has an even size | T |
| SL1 | The `index` of `select`, counted from 0, is smaller than the size of the axis | T |

The definition cannot say these things: PM3 and SL1; that `sqrt` refuses whole numbers (DT5); that the line says the element type of a `convert`, and that `select` keeps any element type (3.7).

**Instructions with rules of their own.** Such a line cannot say everything about these:

| Instruction | Input condition | Output | Rules | Class |
|---|---|---|---|---|
| load X | — | named like the input; no `+` or `after`; the device's own piece is given by `/d` in the output type. An axis that is split can be padded there (below) | LD1 LD2 | T |
| load X[…] | the axes of the whole input, each once. An entry k of an axis with n cells is less than n | as for `load X`, with any name. The axes are those without an entry, in the order of the input (1.1) | LD2 LD4 | T |
| every load of X | all lines give the whole input the same axes in the same order, with the same sizes, without padding, and the same element type. A line without brackets gives it the axes of its output; for how they are split each line speaks for itself. | — | LD5 | T |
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
| pad axis=a n→m, or ..n→×k (1.3) | a has size n, or the bound n, and is neither split nor padded; no `+` | a becomes `n▹m`, or `..n▹×k`. The padded axis may become split on this line; whole axes that are not padded stay whole | PD1 PD2 PD5 | T |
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
| rotate_half axis=a | with a cut into halves (p, q): (−q, p) |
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
- **Padded cells** of a result are the 0 that its type says, also where the formula gives something else for 0, as `add` and `softmax` can, and all other cells are what they would be without padding. This is a duty of every backend, because later instructions rely on it. `moonlet run` and executables leave padded cells out of the computation. No run looks at the values to check it; `moonlet_runtime::check_rules` tests a backend with small values.

PD3 asks for 0 everywhere because it is the only number that a sum keeps. `all_reduce` adds the padded cells of all parts, and 1 on each of two devices would become 2. So an element type without a 0 cannot have padding: `moonlet run` refuses it before it starts.

### 3.4 Communication instructions

A level L has one digit, `L`.

| Instruction | Input condition | Output | Rules | Class |
|---|---|---|---|---|
| all_reduce, switch_reduce over L | `+` contains a digit of L; op=sum | **all `+` of L become replicated** (`+chip` → `^chip`), the rest is kept | AR1 AR2 AR3 | T |
| all_reduce, stage `L[{…}{…}]` | as above | values between stages keep `+`, the last stage resolves it. A value between stages is read by the next stage and by nothing else. A stage lists each device once. After all stages, every device listed has contributed exactly once; all these devices have added in the same order (see below). | AR4 AR5 | T |
| all_reduce, switch_reduce order | a list that has every place of the group once, or `any`; the first group of a stage is in number order | — | AR6 | L |
| all_gather over L, axis=a | a is split over L, and those digits are the **last** (least significant) ones in the parentheses | the digits of L disappear from a, the rest is kept (also `+` of other levels) | AG1 AG2 AG3 | T |
| all_gather order | contains each of 0 … n−1 once, and the device order[k] of the group is the one that holds piece k (section 2) | — | AG4 AG5 | T |
| all_to_all over L, from=a to=b | a is split over L, and those digits are the last ones in the parentheses; b is another axis of the value | the digits of L disappear from a and become the last ones of b, in the same order; the rest is kept (also `+` of other levels, and padding) | AA1 AA2 AA3 | T |
| all_to_all order | contains each of 0 … n−1 once, and the device order[k] of the group is the one that holds piece k of a before, and gets piece k of b | — | AA4 AA5 | T |
| send group=d from=i to=j | the owner of the input is `@d:i`; i ≠ j | only the owner changes, to `@d:j`. With several digits, field by field | SD1 SD2 SD3 | T |

**The order of a sum** (AR5, AR6). `(a + b) + c` and `a + (b + c)` can differ in the last digits, so `order=` says how a group adds what its devices have. A number is a place in the group: devices count in the order of their numbers, and in a stage in the order in which `{…}` lists them.

| Written | Sum |
|---|---|
| `order=[0 1 2 3]` | ((0 + 1) + 2) + 3 |
| `order=[[0 1] [2 3]]` | (0 + 1) + (2 + 3) |
| `order=any` | in any order, which can be another one for every cell. All devices of the group get the same bits, and nothing more is promised |

- **Rounding.** With a list, the sum is made in `f64` and rounded once at the end (3.7). What cannot do that can only have `any`.
- **Always written.** Without `order=`, the line is an error that says what to add. The compiler writes `[0 1 …]`.
- **One sum has one text.** `a + b` and `b + a` have the same bits (those of a NaN do not count). Of two summands, the one with more brackets inside one another comes first, else the one with the smallest number, and brackets that say nothing are left out. So `[1 0 2]` and `[[0 1] 2]` are `[0 1 2]`, and `[0 1 [2 3]]` is `[[0 1] [2 3]]`. Other forms can be read and are printed in this one. In a stage, the first group lists its devices in number order (AR6).
- **Groups in a stage** all have the same order. A device that is alone in a group adds nothing. Groups of different sizes need lines of their own, or `any`.
- **Copies.** Devices that make copies of one sum in different groups must add the same shares in the same order, after all stages. After `chip[{0 5}{1 2}{3 4}]`, `chip[{0 1 3}{5 2 4}]` with `order=[0 1 2]` is right: all add (0 + 5) + (1 + 2) first and then 3 + 4. `chip[{0 1 3}{2 4 5}]` is not. If `any` leaves it open whether copies have the same bits, that is noted: three or more devices in a group, and copies in different groups.
- **Whole numbers** have the same sum in every order, so AR5 and the note do not ask this of them.

`all_gather` has an `order=` too. There it says which piece comes where, so another order gives another value. Here it changes only the last digits.

`order[k]` is the number, within the group, of the device that contributed piece k. The group are the devices that differ only in the level that is gathered, counted in the order of their device numbers. The pieces are numbered in the same way, so `order=` always has number order. Places count and not values: two pieces that hold only padding cannot be exchanged either.

**Another axis** (AA1 – AA5). `all_to_all` divides a value along another axis than before. It is `all_gather` along `from` and then cutting `to`, but a device receives only what it keeps:

```
nvswitch:aa1: all_to_all a group=chip from=tok to=h order=[0 1] → b : {tok:8, h:4/chip} f32
```

The value is the same before and after. Its `order=` is that of `all_gather`, once for the pieces of `from` and once for those of `to`. An axis that is divided over several levels needs one line for each level, the least significant digits first.

A communication instruction waits for its whole group. Therefore F8 only asks that earlier instructions **on this device** have finished.

### 3.5 Rules that need the topology

| Rule | Content | Needs |
|---|---|---|
| L1 | Names of digits and groups are levels of the topology. | level names |
| L2 | The (padded) size divides by the product of the counts in the split. With an upper bound, only a padded axis can be split, and k of `▹×k` divides by that product | level counts |
| L3 | The padded size is the **smallest** multiple of that product that fits. With an upper bound: k of `▹×k` is that product. Judged at a `pad`, for the axis that it pads, and at a `load`, for every axis; there, an axis that is not split has no padding. After an `all_gather` over an inner level the rest of the digits keep the padding, `v:7▹12/(node·chip)` → `v:7▹12/node` | level counts |
| L4 | Owner numbers, from and to are below the count | level counts |
| L5 | The instruction is in the right binary: compute in the leaf, communication in the link of its group, `send` in the link of the first digit where from and to differ, `switch_reduce` in a switch that joins the level. Another link can take the place of that of the level if it joins the same devices: see below | levels ↔ links and switches |
| L6 | The length of order is the number of devices in the group | level counts |
| L7 | The groups of a stage contain all devices of the level | level counts |
| L8 | `+` of inner levels is reduced first | nesting of levels |
| L10 | **A note, not a violation.** The links of the binary of a stage join the devices of each of its groups without going through another device. If not, what the group sends passes other devices, which must forward it | the links |
| L11 | In `unflatten` and `flatten`, every device has **one run** of the cells of the single axis: of the several axes, in the order of the line, each one before the last split one is split into single cells | level counts |
| L12 | `group=` names the level that is `+` in the input (all_reduce, switch_reduce) or that splits the axis (all_gather, all_to_all). Not for stages | level names |

For L5, another link can take the place of that of the level if links of this one kind join the devices that communicate, each group among itself, without going through another device, as in L10. For a `send` these are the device that sends and the one that receives. Take `level node = chip × 4  pcie bw=64` and `edge chip[0] — chip[1]  nvlink bw=900`. Then `nvlink:sd1: send x group=chip from=0 to=1` is right, and `from=0 to=2` is not. An `all_gather` over `group=chip` can be in `nvlink` only if this joins all four chips, as in a ring 0 — 1 — 2 — 3 — 0. Groups without the value do not count. If groups differ in size (`level node[1] = …`), only the link of the level is right.

For L11, take `hidden:8` and `head:4, hd:2`. `/chip` with 2 or 4 chips splits `head`. With `/(node·chip)` for 4 nodes of 2 chips, `node` splits `head` into single cells and `chip` splits `hd`. One level of 8 chips would have to split both, which a digit cannot (N1). If only `hd` is split, a device has cells 0, 2, 4 and 6, which is no run, so `flatten` is refused.

One limit: for **stages** (`group=chip[{…}]`), L5 only checks that the binary is some link kind of the topology. Which link belongs to which stage depends on bandwidths and is decided by whatever generated the program; the text does not say. If groups differ in size (`level node[1] = …`), the count is the one of the `level` line that is not overridden.

### 3.6 Rules for the `return` line

| Rule | Content | Class |
|---|---|---|
| RT3 | Some instruction makes each value named by `return`, and none is named twice | T |
| RT4 | None of these values is a partial sum. No device has the sum, so an `all_reduce` must come first. They can be split: then every device returns its own piece. Padded cells are noted | T |

Topology lines that do not fit together (a missing level or element) are a read error, not a rule violation.

### 3.7 Element types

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
| rename, select, pad, trim, all communication | that of the input. `rename` of the axis with the groups renames it there too |
| unflatten, flatten | that of the input. If the groups are along an axis that is taken apart or put together, they are along the one that counts least afterwards, and that must hold whole groups (DT3) |
| cut | that of the input. If the groups are along the axis that is cut, they are along the new one, and the first cell is the first of a group (DT3) |
| join | that of all operands, which must be the same, also if its values cannot be added. Groups along the axes that are joined are along the new one. A type with a scale for all cells is refused, because the operands can have different scales |
| lookup, update | as for the others below, but the ids do not count |
| a result with an element type in its definition (3.3), such as the numbers of `topk` | that one |
| sqrt, reciprocal | that of the input, which cannot be one of whole numbers: the result need not be whole |
| all others | that of the operands whose values can be added; they must all have the same one. If there is no such operand, what the line says, which must be one whose values can be added |

So a `matmul` of a `bf16` and an `nvfp4` gives `bf16`, and one of two `nvfp4` gives what its line says, for example `bf16`.

**Rounding.** An instruction that is divided can round once more than the undivided one: every partial sum has an element type, so it is rounded, and `all_reduce` adds the rounded sums in `f64` and rounds the whole. The two results can differ in their last digits, with `f64` as with `bf16`.

## 4. What can be judged, and by what

The [samples with a mistake](#6-sample-corpus-and-tools) each contain one:

| Class | What shows the mistake |
|---|---|
| T | the program section alone |
| L | the program and the topology |
| V | only the computed values |
| U | not decided whether it is a mistake |

The samples were chosen by hand, so the proportions mean nothing. Two points matter:

- **Checking text is not a substitute for checking values.** The V samples use a different value or function of the same type: `mul` for `add`, `softmax` for `rmsnorm`, a missing `silu`, another value in a residual. The text is consistent, so no rule applies. Such mistakes show only when values are computed or when the program is compared with its source.
- **Checking values is not a substitute for checking text.** Some broken rules do not change the result, for example padding further than needed (L3) or reducing the outer level first (L8).

## 5. Why the topology is in the file

The program section alone does not contain the counts of the levels: from `{hidden:4/chip}` one cannot tell whether there are 2 or 4 chips. Without the topology section:

- L2, L3, L4, L6 and L7 could not be judged. The sample of L2 has exactly the same program as `valid/hidden-chip`. With 2 chips it is right; with 3, hidden 4 does not divide.
- The size of a piece, and the amount of communication, could not be computed.

The T rules of 3.1 – 3.4 do not need the counts, because states change only by the **names** of digits.

## 6. Sample corpus and tools

The samples are in `crates/moonlet/tests/`. The files are system files.

| What | Content |
|---|---|
| `corpus/valid/`, `corpus/valid.tsv` | Programs without mistakes |
| `mistakes/` | Programs with one mistake each, one file for each topic. A sample says which program of `corpus/valid/` it changes, what it changes, and the rule that this breaks. In `grammar.rs`, `marks.rs`, `operands.rs`, `compute.rs`, `padding.rs`, `communication.rs` and `stages.rs` the mistake can be seen in the program section alone. `topology.rs` needs the topology too, `programs.rs` is between the programs of one file, `loops.rs` is inside a loop or between it and what is around it, `pieces.rs` is about a loop that goes through the pieces of an axis, and `memory.rs` is about the memory that a value is in. In `values.rs` only the computed values show the mistake, in `undecided.rs` it is not decided whether it is one, and `helps.rs` checks what is said to write instead. One more in `topology.rs` is right and only gets a note (L10) |
| `twins.rs` | Compares the standard instructions of 3.3 that need only the axis rules with `op` lines that say the same under other names, in all these files and in programs made at random. They are judged the same, except for the four things that 3.3 names |

These rules have no sample and are covered by unit tests instead: RN2 and RA2 (the output equals the input), and the rules of 3.7, with element types that the tests add. `mistakes/coverage.rs` checks that every other rule has a sample.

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

The pages of the [commands](commands.md) have the details. For models and `compile`, see [models](models.md) and [placements](placements.md).
