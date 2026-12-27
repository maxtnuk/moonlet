# Provisional parts of Moonlet IR

**All of this may change or go away.** It is implemented, so that programs which need it can be written, and to find out whether it is enough. All else is in the [specification](../spec.md), SPEC for short, which can be read without this document.

Each chapter adds to the grammar and the rules of SPEC: how it is written, what it means, its rules, and what reads it. A number such as 3.4 is a section of SPEC, and *question 7* is one of [chapter 6](#6-open-questions), which messages call `SPEC-PROVISIONAL 6.7`.

## 1. One level used as several digits

If a placement uses the 8 chips of a node as 4 · 2, the program starts with one line per such level:

```
split line = "split " level " = " digit ":" number (" × " digit ":" number)+          e.g. split chip = chip.a:4 × chip.b:2
```

The first digit is the outer, most significant one. In the example, for chip c, `chip.a` is c div 2 and `chip.b` is c mod 2.

- **Names.** The digits are named `a`, `b`, `c` and so on in the order of the line, and every other order is a read error. So one program still has one text. There are at most 26.
- **Counts** are only in this line. Two digits can have the same count: `split chip = chip.a:2 × chip.b:2`.
- **No other name looks like this.** The names of levels, axes and loops have no dot. A value can be called `chip.a`, but no value stands where a digit does.

**What it adds to the grammar** of 1.1 and 1.2:

```
file         = … "program" newline ("  " split line)* ("  " program line)* …
digit        = level  or  level "." letter                    a to z, e.g. node, chip.a
```

`<group>` says in what the devices differ that work together: `chip` for all of a level, or some of the digits of a divided level, such as `chip.b` or `chip.a·chip.c`, the outermost first (L12). The digits of level L are those named `L` or `L.a`, `L.b` and so on.

**States** (2). Where the digits `chip.a` and `chip.b` sit inside the device number is stated by the `split` line (see question 7). With `+a ^b`, it is not enough that the sum over a is right for every b: the stages of L9 take each part from any device that has it.

**Rules:**

| Rule | Content | Class, or what it needs |
|---|---|---|
| SP1 | The level of a `split` line exists in the topology, each level has at most one line, and the product of the counts is the count of the level | L |
| N1 | Of a level that is used as several digits, every digit is in exactly one of `/`, `+`, `^` and `@`, and only once | T, levels: L |
| AR5 | If only some digits of L are `+`, L9 says this instead | T |
| L9 | Stages over a level of which only some digits are `+`: devices that differ only in the other digits hold the same part of the sum. After all stages, every device that holds the value has each part exactly once, and all have added in the same order (3.4) | level counts, `split` line |
| L12 | `group=` names exactly the digits of the level that are `+` in the input (all_reduce, switch_reduce) or that split the axis (all_gather, all_to_all), and the level itself if these are all of its digits. Not for stages | `split` line |

As for AR5, L9 does not ask for the same order if the values are whole numbers.

For L9, take 8 chips as `chip.a:4 × chip.b:2` and a value with `+chip.a ^chip.b`. Chips 0 and 1 hold the same part, so `chip[{0 2 4 6}{1 3 5 7}]` is right and `chip[{0 1 2 3 4 5 6 7}]` gives twice the sum. Without stages, `group=chip.a` means the first of these.

**The order of an `all_gather`** (AG4, AG5). `order[k]` is the number, within the group, of the device that contributed piece k. The group are the devices that differ only in the digits that are gathered, counted in the order of their device numbers, so by these digits in the order of the `split` line. The pieces are numbered by the same digits in the order written in the type. So a single digit always has number order, and so have several digits that the type has in the order of the `split` line. With `split chip = chip.a:3 × chip.b:2`, gathering `/(chip.b·chip.a)` needs `order=[0 2 4 1 3 5]`: piece 1 is on chip 2.

**What reads it.** All commands. `moonlet compile` writes the line if a placement divides the devices of a level among two axes.

## 2. Several programs in one file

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

program serve on chip[0..1]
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

A file with one `program` without a name is what 1.2 describes; nothing about it changes. The rules are below, together with what is not supported yet.

**Rules.** The other rules apply to each program, with its own levels and devices. In a named program GR4 takes the place of L5 for compute instructions, and F8 counts only the `after` of its own program.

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

The element type of the result of a `move` is that of the input (DT5).

**What reads it.** `moonlet check`, `show`, `split`, `run`, `build`, and `same` with two systems. `moonlet follow` and `moonlet-cost` refuse it, and the page of `show --html` has only the order. `moonlet compile` does not write it.

The samples (6):

| What | Content |
|---|---|
| `mistakes/programs.rs` | 24 more, made from the files of `corpus/sections/`: at least one for each rule of chapter 2 |
| `corpus/sections/` | 2 files with several programs (chapter 2), without mistakes |

## 3. Instructions that a file defines

A file can use a compute instruction that is not in the table of 1.1 if it says how the instruction treats axes. Any tool can then check, split and join the file without knowing the instruction. The definitions stand between the topology and the first program:

```
file        = "topology" newline ("  " topology line)+ blank line
              [("op " definition newline)+ blank line] program …
definition  = name " " operand (", " operand)* (" " attribute ("=number" or "=decimal"))* " → " made (", " made)* [" " clause (", " clause)*]
operand     = name axes
made        = axes [" " element]                                the element type of this result (3.7)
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
- **Element types.** A result can have one, as the numbers of `top_k` above: `{*, k} i32`. It is one whose values can be added. A result without one follows the rule for all instructions that compute (3.7). If all results have one, the operands need not have the same.
- **On a line**, the attributes follow the operands in this order: axes of operands, new axes, numbers, each in the order in which the definition first names them. There are as many results as the definition has.
- **Partial sums.** Without a clause, no operand can be one (O3). `linear a`: `a` can be a partial sum over a digit d, and the results are partial sums over d then. The other operands must be the same for all numbers of d: neither split by d nor partial over it. `linear (a, b)`: both together, and not one of them alone. So `mul` is `linear a, linear b`, and `add` is `linear (a, b)`. An operand can be in several clauses, as in `op fused a{*}, b{*}, c{*} → {*} linear (a, c), linear (b, c)` for a · b + c.
- **Padding of an axis that is kept** stays in the type. Every backend must leave 0 in the padded cells, for these instructions and for core ones such as `softmax` (3.3). `moonlet check` cannot see whether it does; `check_rules` below can.
- **The order of the axes** of a result is not that of the definition, but that of OP2 (3.3); a new axis is in the place of the old one.
- **What cannot be written like this:** an instruction whose result depends on a split in another way, such as `lookup`, `update`, `rename`, `unflatten`, `flatten`, `cut`, `join` or `pad`. A program in Rust can register those with code for their rule (`moonlet::ops`).
- **Communication** cannot be written like this either. A program in Rust can add an instruction of its own, with the same three things that the ones of 3.4 have: what the result must be, which devices take part, and which binaries can execute it. `load`, `send`, `move` and `loop` are the structure of a program, and there are no others like them.
- **Errors (F2).** An instruction that nobody defines, two definitions of one name in a file, and a definition of a core instruction, or of one registered in the program that reads the file, that differs from it. The error gives the line and the name, and for an unknown instruction what to do.

The definition is a claim about what the instruction computes, and nothing in the file can show that it is true. `moonlet_runtime::check_rules` compares it with an implementation, with padded axes too.

An instruction that a file defines can have several results. The [standard instructions](../spec.md#33-compute-instructions-input-state--output-state) are written in the same way and checked with the same rules, OP1 and OP2 (3.3).

**What reads it.** All commands read the file. `moonlet run` and `build` refuse an instruction that their backend does not have. `moonlet compile` writes the line for an operation of the model that has one.

## 4. Loops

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

There is no way to stop a loop early.

**What it adds to the grammar** of 1.1:

```
layer      = number, or the name of a loop                  e.g. 3, l
```

**States** (2). The name of a loop is a digit for `/` and `+`: its rounds take the place of the group.

**Order** (1.2). A loop has the binaries of all its lines for itself until it ends.

**Rules.** The lines of a body are checked once, whatever the number of rounds, because no rule depends on which round it is. All other rules apply to them too. F3 and F4 count the names around the body as well, and F8 holds for a loop line if it waits for what its body reads from outside.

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

These rules of SPEC say more with loops:

| Rule | Content |
|---|---|
| N1 | A loop is no level: `f32 ^ +i` is right |
| O2 | Loops may cut the piece of a device further: `/core` is read as `/(core·i)` |
| LD4 | In `load X[…]`, an entry k of an axis with n cells is less than n; for the name of a loop, this holds in every round |
| LD5 | An input with the name of a round, `X@l`, is not compared |
| L1 | A digit in `/` and `+` can also be a loop that the line is in (LP2) |
| L2 | The count of a loop is its number of rounds |
| L3 | If loops split the axis too, no loop has more rounds than the actual cells need instead: see below |

For L3 with loops, a round can have any length, so 250 cells in 4 rounds can be padded to 256 (rounds of 64 cells) or to 252. Go through the loops in the split, from left to right, and leave out the levels. A round of the first loop has padded size ÷ its count cells, and one of every later loop has the cells of a round of the loop before it ÷ its own count. For each of them, (count − 1) · the cells of its round must be less than the actual size. So `tok:100▹128/(core·i)` is right with 2 rounds, whatever the number of cores: one round has 64 cells. `tok:100▹192/(core·i)` with 3 rounds is not, because 2 rounds have 128 cells. A device can still have a round of only padding, as a device can have only padding without loops. In a nested loop, the last round of the outer loop can leave rounds of the inner one empty.

**Refused because it is not known:** a value between two stages of a sum that a loop carries (AR4).

**What is executed today.** A loop over layers is not executed as one. `moonlet split` and `moonlet-cost` first write every round out as lines of its own; `moonlet::unroll` does it. `@l` becomes the number of the round, and what the last round yields gets the name of the result. The lines after a loop may then wait for less than the whole loop. It is an error if two lines or values would have the same name, because a name in a body has no `@l`, or if there would be more than 100000 instructions. `moonlet compile --loops` writes files with loops.

A loop that goes through pieces cannot be written out so. `moonlet split` leaves it as it is, with all that is inside of it (`SystemFile::unroll_layers`): it is one instruction of a device program, with its body. Then `moonlet run`, and `moonlet same` with two systems, do the lines of the body once for every round. `moonlet build` and `moonlet-cost` refuse it.

The samples (6):

| What | Content |
|---|---|
| `mistakes/loops.rs` | 38 more, made from the files of `corpus/loops/`: at least one for each rule of chapter 4 |
| `corpus/loops/` | 3 files with loops (chapter 4), without mistakes |

## 5. Memory

A topology can say which memories a device has. A type that ends with `in scratch` is that of a value in the memory `scratch`; every other value is in the default memory. `copy` brings a value from one memory into another, and changes nothing else:

```
  core:cp1: copy x[tok, h/core] → x.s : {tok:64, h:512/core} f32 in scratch  after(core:ld1)
```

**What it adds to the grammar** of 1.1 and 1.2. The topology lines follow those of `edge`, in this order:

```
type          = … element tail [" in " memory]                 the memory that it is in, e.g. in scratch
topology line = …
  "memory " name " of " level "  " kind " size=" number unit (" " key "=" number)* ["  from " memory [" bw=" bandwidth]]
  "compute " instruction (", " instruction)* " in " memory (", " memory)*
unit          = "KiB" | "MiB" | "GiB"                               the largest one that needs no fraction
```

- **`memory scratch of core  scratchpad size=512KiB  from dram bw=32`** says that every `core` has a memory `scratch`. `of` names the device or a level, and the devices of a group share a memory that is `of` it. `from` names the memory that this one exchanges values with, and the bandwidth between them. Exactly one memory has no `from`: the *default memory*, where every value is that does not say otherwise. The kind says who fills the memory. A `dram` and a `scratchpad` are filled by the instructions of the program, and `align=64` rounds the bytes of a piece up to a multiple of 64. A `cache` is filled by the hardware, so no value can be `in` it. A program in Rust can add kinds (`moonlet::memory`).
- **`compute matmul, mul in scratch`**: the devices compute these instructions only with values that are in one of the memories named. An instruction without such a line can be computed in any memory. A name that is not known is only noted, because the topology can be meant for other programs too.
- `memory` lines cannot be combined yet with a group that is different, with other devices added by `element` lines, or with named programs (chapter 2).

**Rules:**

| Rule | Content | Class |
|---|---|---|
| ME1 | `in` names a memory of the topology that the program fills, and not the default one | L |
| ME2 | Only `copy`, `pad` and `trim` have values in two memories, which `from` joins directly, or an instruction whose `compute` line names several. The output of `copy` is in another memory than its input. Its axes, sizes, padding, partial sums and element type are those of the input; like any operand, the input can be cut (O2) | L |
| ME3 | An instruction with a `compute` line reads and writes only values in the memories of that line | L |
| ME4 | The values that are in a memory at one moment are not larger than the memory (below) | L |
| ME5 | `load`, communication, `move` and `return` read and write only values in the default memory | L |

A value that a loop carries stays in one memory (LP4).

**What ME4 counts.** The lines are counted *as they are done*: first the loops over layers are written out as `moonlet split` does it (chapter 4), and the lines are taken in canonical order (1.2). A loop that is left goes through pieces. Its lines are done round by round, all lines of a round before the next one, unless it has `ahead` (see the end). If the loops over layers cannot be written out, because two lines would have one name or there would be too many, every loop is gone through round by round.

1. **When.** A value is there from the line that makes it to the last line that reads it, both included. If no line reads it, it is there during the line that makes it. The values of `return` are there until the last line. So the inputs and the results of a line are there together.
2. **How much.** On one device, the cells of a piece are, for each axis, the size divided by the product of the counts of the digits in its split, rounded up. The size is the padded one if there is padding. An upper bound counts as the size, for `▹×k` rounded up to a multiple of k. The bytes are those that the element type needs for so many cells (3.7), rounded up to a multiple of `align`. A kind of memory that a program adds can say otherwise.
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

**With `ahead`** (chapter 4), the rounds are counted in the order of their turns. For the default memory, everything counts that a device can have while it computes a line, however long the communication takes: a value is there unless all lines that read it are surely over, or the line that makes it surely begins later. What is yielded is there until the end of its round. Values in the other memories are made and read only by lines that compute (ME5). These are done one after the other, so nothing else has to be counted: if no value there is read again after communication, a small memory holds one round, as without `ahead`.

A program that does more than 1000000 lines with all rounds is not counted, which breaks ME4 if the topology has memory lines.

**What ME4 does not say.** Only values are counted, not what an instruction needs for itself while it computes. Free places can also be too small one by one. So a program that breaks ME4 does not fit, but one that keeps it may still not. A backend decides the places before it starts, and stops if there are none. Nothing is counted for a memory that the hardware fills.

`moonlet check --memory` prints for each memory the bytes needed, the first line that needs them, and what is there. It also notes when one device needs more than its part of a memory in which all values together fit. A program that breaks another rule is not counted.

**What is executed today.** `moonlet split` carries values that are `in` a memory. On the CPU, `moonlet run`, `moonlet build`, and `moonlet same` with two systems imitate every memory with ordinary memory. The values are the right ones, but nothing keeps to the sizes, and times say nothing about such a device. They say so on the standard error, once and with the names. A device with memories of its own (`--device-program`) gets the names and refuses a program with one that it does not have. It also gets the sizes, and may use its part: the size divided by the number of devices that share the memory. A run stops if a value has no room, before it starts if the value alone is too large. So a program that keeps ME4 can still stop, if one device holds more than its part. `moonlet-cost` estimates a copy from the `bw=` between the two memories; that devices slow each other down in a memory that they share is not counted. `moonlet compile` leaves all values in the default memory. It stops if a `compute` line does not allow that, or if the values do not fit.

A partial sum can also be read by `copy` (O3).

**Order** (1.2). One rule follows the order of the text: ME4 says what fits if the lines are executed in this order. A backend that executes them in another one must see for itself that the values fit.

The samples (6):

| What | Content |
|---|---|
| `mistakes/memory.rs` | 21 more, made from the files of `corpus/memory/`: at least one for each rule of chapter 5 |
| `corpus/memory/` | 2 files with values in several memories (chapter 5), without mistakes |

## 6. Open questions

Except for 1, 4, 5, 6 and 8, which have been decided and keep their numbers, these points are **undecided**: there is no rule, or there are several readings, or the rule has not been confirmed. Where the text says what the verifier does today, that is a description, not a decision. The samples of RT1, RT2 and LD3 are in `undecided.rs` (section 7).

1. **When must `^d` be written?** Decided: always, or a single `^` if all levels are the same (N1).
2. **Final values.** Decided: a returned value can be split, and is not a partial sum (RT4). May it be padded (RT2)? May there be instructions whose result nobody reads (RT1)? The verifier only notes both.
3. **Reading a piece of a value that was loaded whole.** This is right if the placement does not split the input (as in `x-hidden-chip`), and wrong if the placement splits a weight and every device still loads all of it. The two texts look the same; telling them apart needs the placement. The verifier notes it (LD3), unless only a loop cuts the value: then a device reads all of it, one piece after the other.
4. **Decided: multiplying or adding partial sums.** Allowed where it is arithmetically right, and the definition of the instruction says so with `linear` (chapter 3): a `+` value times a `^` value, and the sum of two values with the same `+`. All else is a violation of O3, such as adding a whole value to a partial sum.
5. **Decided: what is in padded cells.** Always 0, also in cells that `trim` or a table lookup throws away (3.3, PD3). So the number is not written, and a text with one cannot be read.
6. **Decided: `order` when an all_gather covers several digits of one level.** It must give every piece the place that the type gives it (3.4, AG5).
7. **The place of `chip.a` and `chip.b`.** The `split` line (chapter 1) is a proposal for writing it. That the letters follow the order of the line, that the first digit is the most significant, and that the product must equal the count of the level, are part of that proposal.
8. **Decided: the meaning of `rotate_half`.** It cuts the axis into halves (a, b) and produces (−b, a). An odd size is an error (3.3, PM3).
9. **Batch axes in matmul.** An axis that is in both inputs and is not contracted is accepted here. Whether every generator and executor must support it is undecided.
10. **Provisional rules.** These are implemented as described but have not been confirmed: owners and `send`, the notation of stages, the `order` field, `switch_reduce`, the order of digits in parentheses, the order in which digits are gathered, and cutting when reading. So is that `send` waits for both sides, in the way that a communication instruction waits for its whole group (3.4).
11. **May all_gather read a partial sum?** O3 does not list it, but 3.4 says that all_gather keeps the `+` of other levels. The verifier follows 3.4 and accepts it. The same holds for all_to_all.
12. **Axes without a size, `{tok}`.** They appear in the output of a rename with a range condition. Whether they are allowed, and how N2 and L2 treat them, is undecided. The verifier notes them and skips the size rules.
13. **The same axis twice in one type.** No rule forbids `{tok:4, tok:4}`. The verifier only notes it.
14. **A send with several digits of which some have from = to**, such as `group=pod·node from=0·1 to=1·1`. Does the "i ≠ j" of SD3 apply to each field or to all together? The verifier reports a violation only if all fields are equal.

## 7. Files that tools write

The files that `moonlet split` writes, and what the tools do with them, are not rules of the IR. They are described with [`moonlet split`](../commands/split.md#the-folder).

These files say `(provisional)` in their first line: the device programs and `devices.txt` of `moonlet split`, the recordings of `moonlet run --record`, and the times of `moonlet run --times`.
