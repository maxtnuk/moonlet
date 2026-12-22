# Moonlet IR: grammar and state rules

This document defines the text of Moonlet IR, what a value means on each device, and the rules a program must follow. The rules can be checked without running the program. Points that are not decided are collected in section 6.

- Every rule has a name (`F1`, `MM2`, …). The verifier reports these names, and the sample corpus (section 7) uses them.
- The IR is young and its format may change. The `split` line (1.3), named programs with `move` (1.4), `op` lines (1.5) and the device programs (section 8) in particular are provisional.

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
type       = "{" [axis (", " axis)*] "}" tail
axis       = name [":" size ["▹" padded "{" fill "}"]] ["/" split]
split      = digit  or  "(" digit ("·" digit)+ ")"          most significant digit first
digit      = level  or  level "⟨" number "⟩"                e.g. node, chip⟨4⟩
tail       = [" ^" or (" +" digit or " ^" digit)+] (" @" digit ":" number)*
operand    = value "[" [name ["/" split] (", " name ["/" split])*] "]"
```

A name consists of Unicode letters, digits and `_`. Numbers have no leading zeros. A *decimal* is a number that need not be whole, such as `1e-5` (below). Suffixes of value names (`.p`, `.to2`) have no meaning.

The core instructions:

| Executed by | Form |
|---|---|
| leaf | `load X ← ext` |
| leaf | `matmul A[…], B[…] contract=<axis>[,<axis>…]` |
| leaf | `mul A[…], B[…]`; `add A[…], B[…]`; `silu A[…]` |
| leaf | `rmsnorm A[…] over=<axis> eps=<decimal>`; `softmax A[…] over=<axis>`; `rotate_half A[…] axis=<axis>` |
| leaf | `rename A[…] <old axis>→<new axis>`; `lookup E[…], ids[…] axis=<axis>` |
| leaf | `sumsq A[…] over=<axis>`; `rmsnorm_apply A[…], SS[…] over=<axis> n=<actual size> eps=<decimal>` |
| leaf | `pad X axis=<axis> <actual>→<padded> value=<fill>`; `trim X axis=<axis>` |
| link | `all_reduce X group=<level> op=sum`; one stage within a level: `group=<level>[{0 1}{2 3}]` |
| link | `all_gather X group=<level> axis=<axis> order=[0 1 …]` |
| link | `send X group=<digit>[·<digit>…] from=<k>[·<k>…] to=<k>[·<k>…]` |
| switch element | `switch_reduce X group=<level> op=sum` |

Only compute instructions write operands with brackets. `load`, `pad`, `trim` and communication write just the name of the value.

**Decimals.** `eps=` is a finite number that is not negative, an `f64`. It is always written; without it, the line is an error that says what to add. There is one canonical text: the shortest one that is read as the same `f64`, with an exponent (`1e-5`) or without (`0.5`), and without if both are equally long (`0.01`). Other forms, such as `0.00001`, `1E-5` and `1e-05`, can be read and are printed in the canonical one. A number that is too large for an `f64`, or so small that it would be read as 0, is an error.

**Outside the core form.** The following can be read and printed, but this document defines no state rules for them, and the verifier only notes them:

- `load X ← ext at=<digit>:<k>[,<digit>:<k>…]`: only the device at these coordinates reads the input.
- `scatter X group=<level> root=<k> axis=<axis> order=[…]` and `broadcast X group=<level> root=<k>`.
- `rename` with a range condition on the new axis: `rename A[…] {tok → t:tok ≤ <bound>}`, or `rename A[…] {tok → t:tok | <condition> ∧ …}` where a condition is `t ≤ <bound>` or `same <name>(tok, t)`. A bound is an axis (`tok`) or a table looked up by an axis (`slot[tok]`).
- An axis without a size (`{tok}`).

All core instructions have one result. Only an instruction that a file defines (1.5) can have several.

Every other instruction name is an error, unless the file defines it (1.5) or the program that reads the file has added it to its table (`moonlet::ops::Instructions`).

### 1.2 The system file

Symbols not defined here are those of 1.1.

```
file         = "topology" newline ("  " topology line)+ blank line
               "program" newline ("  " split line)* ("  " program line)* "  return " value newline
program line = binary ":" line                    e.g. nvswitch:ar1: all_reduce y.p group=chip op=sum → y : … after(chip:m1)
split line   = see 1.3

topology line (in this order; levels from the inside out):
  "level " name " device"
  "level " name " = " name " × " number "  " link                  a group
  "level " name "[" number "] = " name " × " number "  " link      only the group with this number is different
  "insert " name " = " name " × " number " in " name ["  " link]   a level between two others
  "element " binary "[" range (", " range)* "] " kind
  "edge " end " — " end "  " link ["  replace " level]
link         = kind [" bw=" number]                                bandwidth in GB/s, one direction
range        = number | number ".." number | variable
end          = binary "[" index (", " index)* "]"                  index = (number | variable) ("/" number)*
```

- **Meaning of topology lines.** `level node = chip × 8  nvswitch bw=900` says that one `node` groups 8 `chip`, joined by `nvswitch` links to a switch element `sw.node`. `element` and `edge` add elements and links beyond that. In an `element` or `edge` line, the variable `n` is the number of the group just above the device and `c` the device number inside it; another variable takes the range of the `element` at that position. `c/2` divides rounding down. `replace <level>` removes the links that the `level` line made. An `insert` without a link shares the links of the level around it and adds no switch.
- A separate `.topo` file has the same lines. People write it by hand, so spacing, line order and `#` comments are free. Inside a system file the canonical text above is required, without comments.
- Binaries without instructions are not written. The topology says which binaries exist: the element names, and the link kinds that remain after `replace`.
- `return` names one value. There is no form for returning several.

**Order of instructions.** Keep the order of lines within each binary, and compare only the first remaining instruction of every binary. Among those whose `after` instructions are all written, write one from **a binary other than the leaf first, then the smallest binary name**, and repeat. So whatever `after` names always comes earlier, and communication is written as soon as the value it reads is there. The order of lines has no meaning for execution; only `after` orders it.

- If the order within a binary contradicts `after` so that every first instruction is blocked, an instruction that is not blocked is moved forward by the same rule. The canonical order is the result of running the procedure once more on that order.
- A cycle in `after` (F6) cannot be resolved, so the first instruction of the first binary by the same rule is simply written. An `after` that names a missing instruction (F5) is not waited for. The verifier reports both mistakes.

Reading is strict. A single space or line out of canonical form is an error (F1), so text that is read and printed again is the same byte for byte. The one exception are decimals (1.1), of which other forms can be read. `moonlet check` reports such a line, with its canonical form.

### 1.3 One level used as several digits (provisional)

> **This line is a proposal. It is implemented so that programs which need it can be written, but the syntax has not been settled and may change.**

If a placement uses the 8 chips of a node as 4 · 2, the program starts with one line per such level:

```
split line = "split " level " = " level "⟨" number "⟩" (" × " level "⟨" number "⟩")+          e.g. split chip = chip⟨4⟩ × chip⟨2⟩
```

The first digit is the outer, most significant one. In the example, for chip c, `chip⟨4⟩` is c div 2 and `chip⟨2⟩` is c mod 2.

### 1.4 Several programs in one file (provisional)

> **This syntax is provisional. It is a first step, implemented to find out whether it is enough, and may change or go away.**

Different groups of devices can do different work, for example a CPU that prepares what the chips use. Each group then has a program with a name:

```
file       = "topology" newline ("  " topology line)+ (blank line program)+
program    = "program " name " on " kind "[" span (", " span)* "]" newline ("  " program line)+ ["  return " value newline]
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
  cpu:ld1: load raw ← ext → raw : {tok:8, feat:6} ^
  cpu:ld2: load P ← ext → P : {feat:6, hidden:4} ^
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip}  after(prep/cpu:m1)
  chip:ld1: load W ← ext → W : {hidden:4/chip, ffn:16}
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(pcie:mv1, chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} ^  after(chip:m1)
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
definition  = name " " operand (", " operand)* (" " attribute ("=number" or "=decimal"))* " → " axes (", " axes)* [" " clause (", " clause)*]
operand     = name axes
axes        = "{" ["*"] [", "] [attribute ["..."] (", " attribute ["..."])*] "}"
clause      = ("keep" | "sum" | "whole") " " (attribute | "*")  or  attribute " ≤ " attribute
```

```
op sort x{*, over} → {*, over} whole over
op top_k x{*, over} → {*, k}, {*, k} whole over, k ≤ over

program
  chip:ld1: load x ← ext → x : {tok:8/chip, expert:6}
  chip:t1: top_k x[tok/chip, expert] over=expert k=best:2 → v.s : {tok:8/chip, best:2}, i.s : {tok:8/chip, best:2}  after(chip:ld1)
  …
```

- **Axes.** A name in braces is an attribute of the instruction, and its value is the axis: `over=expert`. With `...` it is a list of axes, `contract=a,b`. `*` stands for all other axes. An axis in several operands must have the same size and split in all of them.
- **What happens to an axis that is split.** `keep`: the pieces are computed alone, and the results are split the same way. `sum`: the axis is not in the results, and a digit d that splits it becomes `+d`. `whole`: the axis must be neither split nor padded. `*` is kept if nothing else is said. **A named axis without a clause is whole**, which can cost communication but never gives wrong values.
- **New axes.** `k ≤ over`: the results have a new axis in the place of `over`. The instruction gives its name and size, `k=best:2`. The size is not larger than that of `over`, which must be whole.
- **Numbers.** `low=number` is an attribute that is a whole number, and `eps=decimal` one that need not be whole (1.1). They have no effect on types.
- **On a line**, the attributes follow the operands in this order: axes of operands, new axes, numbers, each in the order in which the definition first names them. There are as many results as the definition has.
- **Inputs** must not be partial sums (O3).
- **Padding of an axis that is kept** stays in the type with its fill. Every backend must leave that value in the padded cells, for these instructions and for core ones such as `softmax` (3.3). `moonlet check` cannot see whether it does; `check_rules` below can.
- **What cannot be written like this:** an instruction whose result depends on a split in another way, such as `lookup`, `rename`, `pad` or a slice. A program in Rust can register those with code for their rule (`moonlet::ops`).
- **Communication** cannot be written like this either. A program in Rust can add an instruction of its own, with the same three things that the ones of 3.4 have: what the result must be, which devices take part, and which binaries can execute it. `load`, `send` and `move` are the structure of a program, and there are no others like them.
- **Errors (F2).** An instruction that nobody defines, two definitions of one name in a file, and a definition of a core instruction, or of one registered in the program that reads the file, that differs from it. The error gives the line and the name, and for an unknown instruction what to do.

The definition is a claim about what the instruction computes, and nothing in the file can show that it is true. `moonlet_runtime::check_rules` compares it with an implementation, with padded axes too.

## 2. What a state means

For every digit, a value is in one of four states:

| Written | Meaning |
|---|---|
| `axis/d` | concatenating the pieces of the group d along the axis gives the whole value |
| `+d` | the sum over the group d is the whole value (a partial sum) |
| `^`, `^d` | the value is the same for every d (replicated) |
| `@d:k` | only the devices whose number on d is k hold the value (the owners) |

The size of the piece on one device = padded size (or actual size, if not padded) ÷ the product of the counts of the digits in the split. The number of the piece is the mixed-radix number in the order written: with `/(node·chip)`, device (n, c) holds piece n·C + c; with `/(chip·node)`, piece c·N + n. Where the digits `chip⟨4⟩` and `chip⟨2⟩` sit inside the device number is stated by the line of 1.3 (see 6.7).

Padding `ffn:16▹18{0}` means that the axis has 16 actual cells, extended to 18 with cells that hold 0.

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
| N1 | In one value, a digit appears in only one of `/`, `+` and `@`. A level and a digit of it, `chip` and `chip⟨4⟩`, count as the same here | T |
| N2 | Axes of the same name have the same actual size everywhere | T |
| N3 | The padded size is larger than the actual size | T |
| N4 | A digit that splits an axis or is a partial sum is not marked `^` | T |
| N5 | Every replicated digit is marked `^d` (or a single `^` if all are) | U (6.1) |
| N6 | The fill `{v}` of a padded axis is the one of the value read | T |

### 3.2 Operands

| Rule | Content | Class |
|---|---|---|
| O1 | The axes in brackets, and their order, are those of the line that makes the value | T |
| O2 | The splits in brackets are those of the line that makes the value. If the axis is whole there, a device may cut its own copy and read only a piece. An axis that is already split can be neither cut further nor read as whole | T |
| O3 | A partial sum is read only by `all_reduce`, `switch_reduce` and `send` (see 6.4 and 6.11) | T |
| O4 | A value with owners is read only by those owners | T |

### 3.3 Compute instructions: input state → output state

The input state is the split written in the brackets, i.e. after cutting. If one digit splits different axes in the two inputs, the pieces do not match and cannot be used together (MM1, EW1, LK1).

| Instruction | Input condition | Output | Rules | Class |
|---|---|---|---|---|
| load | — | named like the input; no `+`, padding or `after`; the device's own piece is given by `/d` in the output type | LD1 LD2 | T |
| matmul | contract axes are in both inputs; axes in both have the same size and split | axes = remaining axes of A, then new axes of B. **A digit d that splits a contract axis becomes `+d`**; `/d` of other axes is kept | MM1 MM2 | T |
| mul, add | axes in both inputs have the same size and split | axes = A, then new axes of B; splits kept | EW1 EW2 | T |
| silu | — | same as the input | AP1 | T |
| rmsnorm over=a eps=, softmax over=a | a is neither split nor padded | same as the input | NM1 NM2 | T |
| rotate_half axis=a | a is neither split nor padded, and has an even size | same as the input | PM1 PM2 PM3 | T |
| rename a→b | a exists, b does not | only the name changes | RN1 RN2 | T |
| lookup axis=a | a is an axis of the table | axes = axes of ids, then the remaining axes of the table. **A digit d that splits a becomes `+d`** (a device contributes 0 for rows it does not hold); other splits are kept; the padding of a disappears | LK1 LK2 | T |
| sumsq over=a | a is split | a disappears. **A digit d that splits a becomes `+d`** | SS1 SS2 | T |
| rmsnorm_apply x, ss over=a n= eps= | type of ss = x without a; ss has no `+` (O3); n = the **actual** size of a | same as x | RA1 RA2 RA3 | T |
| pad axis=a n→m | a has size n and is neither split nor padded; no `+` | a becomes `n▹m{v}`. The padded axis may become split on this line; whole axes that are not padded stay whole | PD1 PD2 PD5 | T |
| pad value | value = the `{v}` in the type = 0, the identity of the sum | — | PD3 PD4 | T |
| trim axis=a | a is padded and not split | the `▹` of a disappears | TR1 TR2 | T |
| defined in the file (1.5) | what its `whole` clauses say; axes in several inputs have the same size and split; a new axis is not longer than the one it replaces | what its `keep` and `sum` clauses say, for every result; all results have the same owners (O4) | OP1 OP2 | T |

A split axis is normalised with `sumsq`, then `all_reduce`, then `rmsnorm_apply`.

**What they compute.** Axes are matched by name. An operand that does not have an axis has the same value everywhere along it.

| Instruction | A cell of the result |
|---|---|
| matmul | the sum of a · b over the contract axes |
| mul, add | a · b, a + b |
| silu | x / (1 + exp(−x)) |
| softmax over=a | exp(x − m) / Σ exp(x − m), where m is the largest x along a, and Σ is along a |
| rmsnorm over=a eps=e | x / √(mean of x² along a + e) |
| sumsq over=a | Σ x² along a |
| rmsnorm_apply over=a n= eps=e | x / √(ss / n + e) |
| rotate_half axis=a | with a cut into halves (p, q): (−q, p) (see 6.8) |
| rename, pad, trim | x; what `pad` adds is its `value` |
| lookup axis=a | the row of the table whose number along a is the id, counted from 0 in the whole table; 0 if this device does not hold the row |

- **eps** keeps a line of zeros from being divided by 0. With `eps=0`, the result of such a line is NaN. The two halves of a divided `rmsnorm` compute the same only if `rmsnorm_apply` has the `eps` of the `rmsnorm`. No rule can check that, because the text does not say what a `rmsnorm_apply` comes from; `moonlet compare` can show it.
- **An id** must be an integer and the number of an actual row, not of a padded one. Nothing else is checked by looking at values.
- **Padded cells** of a result are the 0 that its type says, also where the formula gives something else for 0, as `add` and `softmax` can, and all other cells are what they would be without padding. This is a duty of every backend, because later instructions rely on it. `moonlet run` and executables leave padded cells out of the computation. No run looks at the values to check it; `moonlet_runtime::check_rules` tests a backend with small values (1.5).

PD4 asks for 0 because padded cells either enter a sum or are thrown away. Whether cells that are thrown away (`trim`, table lookup) must be 0 too is undecided (6.5).

### 3.4 Communication instructions

The digits of level L are those named `L` or `L⟨n⟩`.

| Instruction | Input condition | Output | Rules | Class |
|---|---|---|---|---|
| all_reduce, switch_reduce group=L | `+` contains a digit of L; op=sum | **all `+` of L become replicated** (`+chip` → `^chip`), the rest is kept | AR1 AR2 AR3 | T |
| all_reduce, stage `L[{…}{…}]` | as above | values between stages keep `+`, the last stage resolves it. A value between stages is read by the next stage and by nothing else. A stage lists each device once. After all stages, every device listed has contributed exactly once; if only some digits of L are `+`, L9 says this instead | AR4 AR5 | T |
| all_gather group=L axis=a | a is split over L, and those digits are the **last** (least significant) ones in the parentheses | the digits of L disappear from a, the rest is kept (also `+` of other levels) | AG1 AG2 AG3 | T |
| all_gather order | contains each of 0 … n−1 once, and the device order[k] of the group is the one that holds piece k (section 2) | — | AG4 AG5 | T |
| send group=d from=i to=j | the owner of the input is `@d:i`; i ≠ j | only the owner changes, to `@d:j`. With several digits, field by field | SD1 SD2 SD3 | T |

`order[k]` is the number, within the group, of the device that contributed piece k. The group are the devices that differ only in the digits that are gathered, counted in the order of their device numbers, so by these digits in the order of the `split` line. The pieces are numbered by the same digits in the order written in the type. So a single digit always has number order, and so have several digits that the type has in the order of the `split` line. With `split chip = chip⟨3⟩ × chip⟨2⟩`, gathering `/(chip⟨2⟩·chip⟨3⟩)` needs `order=[0 2 4 1 3 5]`: piece 1 is on chip 2. Places count and not values: two pieces that hold only padding cannot be exchanged either.

A communication instruction waits for its whole group. Therefore F8 only asks that earlier instructions **on this device** have finished. That `send` waits for both sides in the same way is provisional (6.10).

### 3.5 Rules that need the topology

| Rule | Content | Needs |
|---|---|---|
| L1 | Names of digits and groups are levels of the topology | level names |
| L2 | The (padded) size divides by the product of the counts in the split | level counts |
| L3 | The padded size is the **smallest** multiple of that product that fits | level counts |
| L4 | Owner numbers, from and to are below the count | level counts |
| L5 | The instruction is in the right binary: compute in the leaf, communication in the link of its group, `send` in the link of the first digit where from and to differ, `switch_reduce` in a switch that joins the level | levels ↔ links and switches |
| L6 | The length of order is the number of devices in the group | level counts |
| L7 | The groups of a stage contain all devices of the level | level counts |
| L8 | `+` of inner levels is reduced first | nesting of levels |
| L9 | Stages over a level of which only some digits are `+`: devices that differ only in the other digits hold the same part of the sum. After all stages, every device that holds the value has each part exactly once | level counts, `split` line |

For L9, take 8 chips as `chip⟨4⟩ × chip⟨2⟩` and a value with `+chip⟨4⟩ ^chip⟨2⟩`. Chips 0 and 1 hold the same part, so `chip[{0 2 4 6}{1 3 5 7}]` is right and `chip[{0 1 2 3 4 5 6 7}]` gives twice the sum. Without stages, `group=chip` means the first of these.

One limit: for **stages** (`group=chip[{…}]`), L5 only checks that the binary is some link kind of the topology. Which link belongs to which stage depends on bandwidths and is decided by whatever generated the program; the text does not say. If groups differ in size (`level node[1] = …`), the count is the one of the `level` line that is not overridden.

### 3.6 Rules for the `split` and `return` lines

| Rule | Content | Class |
|---|---|---|
| RT3 | Some instruction makes the value named by `return` | T |
| SP1 | The level of a `split` line exists in the topology, each level has at most one line, names of digits do not repeat, and the product of the counts is the count of the level (provisional, 1.3) | L |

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

**Refused because it is not supported yet**, always with a violation and never silently: a `move` from a program on several devices (MV1), communication between devices of an added kind (MV5), `return` in several programs (RT3), `split` lines in a named program (SP1), a value with padding other than 0 that goes to another program (PD4), and devices in groups that an overridden `level` line or an `insert` without a link makes (GR2). There is no way to write that a program runs repeatedly, or that two programs overlap in time.

## 4. What can be judged, and by what

The samples in `corpus/invalid` each contain one mistake:

| Class | Samples | What shows the mistake |
|---|---:|---|
| T | 69 | the program section alone |
| L | 10 | the program and the topology |
| V | 5 | only the computed values |
| U | 5 | not decided whether it is a mistake |

The samples were chosen by hand, so the proportions mean nothing. Two points matter:

- **Checking text is not a substitute for checking values.** The V samples use a different value or function of the same type: `mul` for `add`, `softmax` for `rmsnorm`, a missing `silu`, another value in a residual. The text is consistent, so no rule applies. Such mistakes show only when values are computed or when the program is compared with its source.
- **Checking values is not a substitute for checking text.** Some broken rules do not change the result, for example padding further than needed (`l3-pad-more`) or reducing the outer level first (`l8-outer-first`).

## 5. Why the topology is in the file

The program section alone does not contain the counts of the levels: from `{hidden:4/chip}` one cannot tell whether there are 2 or 4 chips. Without the topology section:

- L2, L3, L4, L6 and L7 could not be judged. `invalid/l2-count` has exactly the same program as `valid/hidden-chip`. With 2 chips it is right; with 3, hidden 4 does not divide.
- The size of a piece, and the amount of communication, could not be computed.

The T rules of 3.1 – 3.4 do not need the counts, because states change only by the **names** of digits.

## 6. Open questions

Except for 6 and 8, which have been decided and keep their numbers, these points are **undecided**: there is no rule, or there are several readings, or the rule has not been confirmed. Where the text says what the verifier does today, that is a description, not a decision.

1. **When must `^d` be written?** Either for every replicated digit, or only a single `^` when all digits are replicated. Both kinds of text exist. The verifier notes the difference (N5). Sample: `u-caret-drop`.
2. **Final values.** Must the returned value be whole (RT2)? May there be instructions whose result nobody reads (RT1)? The verifier only notes both. Samples: `u-gather-drop`, `u-trim-drop`, `u-dead`.
3. **Reading a piece of a value that was loaded whole.** This is right if the placement does not split the input (as in `x-hidden-chip`), and wrong if the placement splits a weight and every device still loads all of it. The two texts look the same; telling them apart needs the placement. The verifier notes it (LD3). Sample: `u-load-whole`.
4. **Multiplying or adding partial sums.** Multiplying a `+` value by a `^` value, or adding two values with the same `+`, is arithmetically right. Whether it is allowed is undecided; the verifier notes it (O3). What is arithmetically wrong, such as adding a whole value to a partial sum, is a violation of O3.
5. **The value of padded cells that are thrown away.** Must cells that `trim` or a table lookup discards also be 0? The result does not show it. Sample: `pd3-value-trimmed`.
6. **Decided: `order` when an all_gather covers several digits of one level.** It must give every piece the place that the type gives it (3.4, AG5).
7. **The place of `chip⟨4⟩` and `chip⟨2⟩`.** The `split` line (1.3) is a proposal for writing it. That the first digit is the most significant, and that the product must equal the count of the level, are part of that proposal.
8. **Decided: the meaning of `rotate_half`.** It cuts the axis into halves (a, b) and produces (−b, a). An odd size is an error (3.3, PM3).
9. **Batch axes in matmul.** An axis that is in both inputs and is not contracted is accepted here. Whether every generator and executor must support it is undecided.
10. **Provisional rules.** These are implemented as described but have not been confirmed: owners and `send`, the notation of stages, the `order` field, `switch_reduce`, the order of digits in parentheses, the order in which digits are gathered, and cutting when reading.
11. **May all_gather read a partial sum?** O3 lists only `all_reduce`, `switch_reduce` and `send`, but 3.4 says that all_gather keeps the `+` of other levels. The verifier follows 3.4 and accepts it.
12. **Axes without a size, `{tok}`.** They appear in the output of a rename with a range condition. Whether they are allowed, and how N2 and L2 treat them, is undecided. The verifier notes them and skips the size rules.
13. **The same axis twice in one type.** No rule forbids `{tok:4, tok:4}`. The verifier only notes it.
14. **A send with several digits of which some have from = to**, such as `group=pod·node from=0·1 to=1·1`. Does the "i ≠ j" of SD3 apply to each field or to all together? The verifier reports a violation only if all fields are equal.

## 7. Sample corpus and tools

The samples are in `crates/moonlet/tests/corpus/`. Each is a system file.

| What | Content |
|---|---|
| `valid/`, `valid.tsv` | 18 programs without mistakes; they cover all 18 core instructions |
| `invalid/`, `invalid.tsv` | 90 programs with one mistake each: the base, the changed instructions (`-` removed, `+` added) or `topology`, the rule broken and the class |
| `sections/`, `sections.tsv` | files with several programs (1.4): 2 without mistakes, and at least one that breaks each rule of 3.7 |
| `make_invalid.py` | generates `invalid/` and `invalid.tsv` from `valid/` |

Six rules have no sample and are covered by unit tests instead: NM2, PM2, RN2 and RA2 (the output equals the input), and OP1 and OP2 (1.5).

```bash
# in crates/moonlet/tests/corpus
python3 -B make_invalid.py <new folder> <new tsv>        # then compare with invalid/ and invalid.tsv
```

The tools:

```bash
moonlet check <system file> …                 # read, print back, apply all rules
moonlet topo <.topo file> …                   # canonical form, levels, binaries
moonlet split <system file> -o <new folder>   # system file → device programs (section 8)
moonlet join <folder>                         # check them, and print the system text they make
moonlet run <folder> --inputs <folder> --results <new folder> …   # run them (section 8.1)
moonlet compare <system file> <changed system file> --random <seed>   # do both compute the same? (section 8.3)
moonlet time <system file> --random <seed>    # how long each instruction takes on this computer (section 8.4)
```

## 8. Device programs (provisional)

> **This format is provisional and may change.** The files are generated from a system IR, which stays the only source. Nobody edits them.

`moonlet split` writes a folder:

| File | Content |
|---|---|
| `system.ir` | a copy of the system IR, byte for byte |
| `<name>.prog` | a device program. Devices that do the same share one file |
| `run.plan` | which device runs which program |

```
program file = "moonlet device program (provisional)" newline
               "source " fingerprint newline
               "levels " level " × " number (", " level " × " number)* newline      all levels, outermost first
               (split line newline)*                                                as in 1.3
               ("op " definition newline)*                                          those of the system (1.5)
               newline "program" newline ("  " step newline)* ["  return " value newline]
step         = program line of 1.2; in a send, "recv" replaces "send" on the devices that receive
plan file    = "moonlet run plan (provisional)" newline "source " fingerprint newline (device newline)+
device       = "device " number [" " kind] (" " level ":" number)+ " runs " name    every device once, in the order of their numbers;
                                                                                    the kind if the programs of the system have names
fingerprint  = "fnv1a64:" 16 hexadecimal digits, lower case
```

- **Fingerprint.** The 64-bit FNV-1a hash of the bytes of `system.ir`. It notices files that were mixed by accident. It gives no security: anyone can make another file with the same value.
- **Device number.** The coordinates are the digits of the device number, outermost level first. With `levels node × 2, chip × 4`, device 6 is chip 2 of node 1.
- **Which device has which line.** A device has a compute or collective instruction if it holds the output: all devices do, unless the type names owners (`@node:0`). `send` is on the devices at `from`, `recv` on those at `to`; the other coordinates of the two ends are equal, and the output type says which receivers there are. Both keep the instruction name, so they can be paired. `return` is in the programs of the devices that hold the value.
- **Lines are not specialised.** They are those of the system, so a device finds its piece, its group and its peer from the line, the levels and its own coordinates (section 2 and 3.4). The group of a collective are the devices that differ only in the digits of the level that are partial (`all_reduce`, `switch_reduce`) or split the axis (`all_gather`) in the input. They are counted in the order of their numbers, and `order=` refers to that. A device that a stage does not list keeps its value.
- **Named programs** (1.4). Instead of `levels` and `split` lines there is `section <name>`, the program of this device, and then one line for every program of the system: `devices train on chip 0 1  levels chip × 2`, the numbers of its devices in this run and its levels. The devices that some program uses are numbered in the order of the first kind and then the `element` lines, and `run.plan` gives their kind and their coordinates in the topology (`device 2 cpu cpu:0 runs p1`). A `move` is in the programs of the devices that receive it and, with the name of its program in front (`train/pcie:mv1: move …`), in that of the sender. In "levels" and "digits" above, the devices are counted within the program.
- **`after`** is kept unchanged. It can name an instruction that the device does not have; the device does not wait for it.
- **Order.** The lines of every program are in the order of the system (1.2). So all devices follow one common sequence, and blocking communication cannot deadlock: among the instructions at which devices wait, take the first one in that sequence. No device that takes part in it can be past it, and none waits before it, so all of them reach it and it runs. A runtime that overlaps work by `after` must keep the order of communication in some other way.

`moonlet join` accepts a folder only if the fingerprints, levels and definitions agree, `run.plan` has every device once with its kind and coordinates, every line is a line of `system.ir` in the same order, every device holds exactly the values that their types say and has them before reading them, all devices of a group and both ends of a `send` have the instruction, and the programs together give `system.ir` byte for byte. The programs contain neither the links of the topology nor the order of two instructions that no device has both of; these come from `system.ir`.

Not supported yet, and refused by `moonlet split`: a system that breaks a rule, everything outside the core form (1.1), levels whose groups differ in size, stages over only a part of a level, and an instruction added by a program (1.5) that gathers or hands out pieces over several digits in an order other than that of the `split` line and has no `order=`.

### 8.1 Running device programs (provisional)

This describes what `moonlet run` does today. The file formats and options may change.

```
moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
moonlet run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
moonlet run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>
```

The first form starts one process per device with the second form (or, with `--built`, the executables of 8.2), waits for them, and puts the result together. The second form is one device of a joint run. The third form is one device alone.

- **Execution.** A device executes the lines of its program one after the other, and drops a value after its last use. Before it starts, it checks the folder as `moonlet join` does, asks the backend about every instruction, and compares the shapes of the inputs with the program. `switch_reduce` is not supported: no process stands for a switch.
- **Elements** are `f64`. The IR does not say what an element is; this is an open point.
- **Inputs.** `<value>.npy` for every loaded value: the whole value, little-endian `f64`, C order. A device reads only the cells of its own piece. The inputs of a named program are in a folder with its name: `prep/raw.npy`.
- **Device programs.** `--device-program cpu=<file>` starts that file, with the arguments of the second form, for every device whose kind is `cpu`. Only files given like this are used, none is searched for by the name of a kind; a file name without `/` is looked up in `PATH`, as in a shell. All other kinds run in `moonlet` itself, on its CPU backend, or with `--built` as their executables. The first form does not ask such a program beforehand what it can execute; it finds that out itself before it meets the others.
- **Results.** Device k writes the piece it returns to `<value>.device<k>.npy`. The first form also writes `<value>.npy`, the whole value, padding included. Copies of the same piece must have the same bits. A partial sum cannot be put together.
- **Meeting.** Device 0 listens at the address; port 0 means any free port, and the device prints which one it is. The other devices connect to it, and all compare the fingerprint and the number of devices. A difference, a device that appears twice, and a device that does not appear in time are errors on all devices.
- **Only loopback addresses are accepted,** because the connections are neither authenticated nor encrypted.
- **Sums.** `all_reduce` computes `((x₀ + x₁) + x₂) + …` once, in the order of the device numbers in the group. So all devices get the same bits. They can differ in rounding from the undivided computation.
- **Messages** carry the name of their instruction (`nvswitch:ar1`). If a device gets a message of another instruction, that is an error.
- **Failures.** A device that fails tells the others why. If a process dies, whoever waits for it stops with an error that names it. The first form ends the devices that do not stop by themselves within two seconds. A device that hangs without ending is not noticed.
- **No process stays behind.** The first form sets the variable `MOONLET_STOP_ON_EOF` for the processes it starts and keeps their standard input open. A device with this variable ends when its standard input ends, so it ends also if the process that started it is killed. Ctrl-C needs nothing else.
- **Recording.** `--record` writes, for every device, `device<k>/<binary>.<id>.npy` for every communication instruction that gave it a value (`train.pcie.mv1.npy` in a named program; `nvswitch.rs1#2.npy` for the second value that one instruction receives, which none of 1.1 does), and at the end `device<k>/recording.txt` with the fingerprint and the number of the device. `--replay` takes the values from there, ignores what the device sends, and gives the same bits as the joint run if the inputs are the same. The recording does not contain the inputs, so it does not notice other ones.

### 8.2 Executables (provisional)

This describes what `moonlet build` does today.

```
moonlet build <folder> -o <new folder> [--moonlet <folder>]
moonlet run <folder> --built <folder> --inputs <folder> --results <new folder> [--record <new folder>] [--timeout <seconds>]
<executable> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>] [--source <fingerprint>]
<executable> --inputs <folder> --results <folder> --device <number> --replay <recording> [--source <fingerprint>]
```

- **What is written.** For every program `<name>.prog` an executable `<name>`, and the folder `rust-source` with a cargo package that has one source file per program. The folder is checked as `moonlet join` does. Instructions that cannot be built are listed, and then nothing is written. If cargo fails, `rust-source` stays, to be looked at.
- **The source.** Each instruction is preceded by its line. Shapes are constants. What depends on the device, namely the cells of its pieces and the members of its groups, is a `match` over the devices that run the program, so the source grows with their number. Computation is written as loops. Communication calls the same transport as the interpreter.
- **Named programs** (1.4) are built like others. The sender of a `move` has one `send` per receiver, with the block that the receiver gets. All programs of the folder are built, so all kinds of devices must do with the instructions that can be built, also a kind for which `--device-program` names another program later.
- **An executable is a device of 8.1**: inputs, results, meeting, messages, failures and recordings are the same, and `MOONLET_STOP_ON_EOF` has the same effect. So built and interpreted devices can take part in one run, and one kind can replay a recording of the other.
- **Same bits.** The source goes through the cells in the same order as the interpreter, with the same formulas (3.3), so the results are equal bit for bit.
- **What an executable checks.** It contains the fingerprint, the number of devices, and the devices that run its program. It refuses another device number, and with `--source` another fingerprint than its own; `moonlet run --built` gives it that of the folder. It does not read the folder of the programs. Started by hand, it notices devices of another system when they meet.
- **Finding Moonlet.** The source is linked with the crate `moonlet-device` by its path: in the folder given with `--moonlet`, or else in the one that the tool was built from. If it is not there, that is an error. Moonlet is not on crates.io.
- **Not done:** other hardware than the CPU, overlapping of work, and optimisation beyond that of `rustc`.

### 8.3 Comparing two systems (provisional)

This describes what `moonlet compare` does today.

```
moonlet compare <reference> <changed> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
```

It splits both system files, runs both as in 8.1 with the same inputs, and compares the returned values. The verifier cannot do this: it does not know what a program is meant to compute (section 4).

- **What must agree.** The inputs (names, with that of the program in front if it has one; axes in the same order; whole sizes, padding included) and the returned value (the same, but without the name of the program). If not, nothing is run. How values are split, how many devices there are, and all other values can differ.
- **Inputs.** `--inputs` is the folder of 8.1. `--random` draws every cell between −1 and 1; the same seed gives the same inputs.
- **Random ids.** An input that is the `ids` of a `lookup` gets numbers of rows instead: integers from 0 and below the number of rows of the table, without padding. It is found through `pad`, `trim`, `rename`, `all_gather`, `send` and `move`, in either of the two systems. With several tables the smallest one counts, so the last rows of the others are never read. If the input is computed with too, it has the same integers there. If the ids are computed from an input in another way, the input is drawn between −1 and 1, and the run stops at the first id that is not a row.
- **Tolerance.** With r = 10⁻¹⁰, or the number given, a cell may be off by **r × the largest absolute value in the result of the reference**. Another order of adding n products changes a sum by about √n · 10⁻¹⁶ of its size, so there is room for rounding and hardly any for mistakes. It is not a proof: a mistake with a smaller effect passes.
- **Answers.** `same`; `different`; `nothing proven`; `not compared`, if the systems do not fit together or one of them did not run. With several seeds, one `different` decides, and otherwise one `nothing proven`. The exit code is 0 only for `same`, 1 for the other three, and 2 for wrong usage or a file that cannot be opened.
- **Nothing proven** means that the results look equal and would also do so for many wrong programs: both have NaN or the same infinity in one place, every cell is 0, all cells (if there are several) have the same value, there are no cells, or more than one cell in 100 is off by more than r times its own size and passes only because another cell is much larger. A NaN or infinity on one side only is a difference.
- **Notes.** Said, but not a failure: an input in `--inputs` whose cells are all equal, and two files with the same text.
- **The first value that differs.** After `different`, both run once more and keep all values. Those with the same name (in programs of the same name), the same axes and the same sizes without padding are compared in the order of the reference. A partial sum is added up first. Not compared are values between the stages of a reduction, more generally every `+` value that communication made. A name can mean something else in the changed file, so this is a hint.
- **The last line is JSON**: `result`, `why` (text or null), `value`, `largest_difference`, `at` (seed, cell, both numbers), `allowed`, `same_bits`, `hidden_cells` (cells that pass only because of larger ones), `first_different` (value, the instructions that make it, cell, both numbers) or null, `notes`, `tolerance`, `seeds`. For `not compared` there are only `result`, `why`, `tolerance` and `seeds`. NaN and infinity are strings.
- **Files** are in the folder for temporary files (`TMPDIR`) and are removed at the end, but not if the process is killed.

### 8.4 Times (provisional)

This describes what `moonlet time` does today.

```
moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]
```

**These are the times of this computer: its CPU and its loopback network, not those of the hardware that the topology describes.** They show where a program waits and what its parts cost here. They do not say which of two placements is faster on real chips and links.

- **Runs.** One process per device, as in 8.1, runs its program once to warm up. Then it runs 10 times (or the number of `--repeat`) with a clock at both ends of every line, and as many times without, in turns. All devices start each run together, within the time of one small `all_reduce`.
- **Times** are the median, the quartiles and the extremes over these runs. Sums per device add up medians, so the parts need not give the whole exactly.
- **Waiting and moving.** In communication, a device waits until the last device that it needs has reached the instruction: all of the group in a collective, the sender in a receive. The rest of its time is moving data (and adding, in a reduction). Data that moves while somebody is still missing counts as waiting. A sender waits only if it was still sending when the last receiver came; a message that fits into the buffers on the way needs no receiver. `waits_for` is the device that came last most often, if there was waiting in at least half of the runs.
- **Reading files** is part of the run, since the `load` lines are, and is shown on its own. Another device can wait for it. Starting the processes, checking the programs and connecting is not part of the run and is given as one number.
- **What measuring costs** is shown in two ways: the time of whole runs with and without clocks at the lines, and the number of clock readings times the time of one. If the first difference is smaller than the spread, only the second one says something.
- **Memory.** The peak of the process (`VmHWM`, so only on Linux; it contains the program itself), and the most bytes that the values of the device need at once, counted from their shapes. Messages and copies within an instruction are only in the first.
- **The last line is JSON**: `warning`, `runs`, `whole_us`, `whole_without_clocks_us`, `clock_reading_us`, `start_us`, `longest` (the instruction that takes longest, without waiting and files), `devices` and `instructions`, one entry per device and line. All times are in microseconds. If it fails, there is no JSON and the exit code is 1.
- **Not done:** executables of 8.2 and other device programs (`--device-program`) are not timed.

Neither command changes what `moonlet run` does. Both start the devices with options that are only meant for them (`--values`; `--times` and `--repeat`).
