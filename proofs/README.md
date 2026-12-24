# Proofs of the core rules

The type of a value in Moonlet IR says which part of it each device has. This folder proves, for the most important instructions, that the rules of [SPEC.md](../SPEC.md) keep this promise. The proofs are written in [Lean 4](https://lean-lang.org), a program that checks every step of a proof. You do not need to know Lean to read this page.

## What is proved

**In a program that keeps the rules, putting the pieces of any value together as its type says gives the value that the undivided program computes.** This holds for every cell and from every replica, for any number of devices, any sizes and any inputs. The theorem is `program_sound` in [Program.lean](Moonlet/Program.lean).

"Put together" means: concatenate along `axis/d`, add over `+d`, take any of the copies for `^d`. The undivided program has the same lines, but `all_reduce`, `all_gather` and cutting an operand do nothing there.

### Instructions that compute

The proof does not know what `add` or `softmax` computes. An instruction is any function, with one rule for each axis, as in an `op` line (SPEC 1.5). `Op.Obeys` in [Ops.lean](Moonlet/Ops.lean) says what the rules mean for the function:

| Rule | If the axis is cut into pieces |
|---|---|
| `keep` | from piece p of the operands, the function makes piece p of every result |
| `sum` | the results from all pieces, added up, are the whole result |
| `whole` | nothing is promised, so the axis must not be split |

An operand that does not have the axis is the same for every piece. There can be several operands and several results, and a new axis can take the place of a whole one (`k ≤ over`).

These three do not say when an operand may be a **partial sum**. That needs a fourth property, here called *additive*: adding two values to an operand adds the results. An `op` line says it with `linear`. It belongs to operands, not to axes. `add` is additive in both operands *together*, so both must have the same `+`. `mul` and `matmul` are additive in each operand *alone*, so one can have a `+` over which the other is replicated. `silu` and `softmax` are not additive.

`op_sound` proves once, from these properties alone, that the results are right. A new instruction needs only a proof that its function obeys its own rules:

| Instruction | Rules | Proof |
|---|---|---|
| `silu` and any function of one cell, `add`, `mul` | `keep` for all axes | [CoreOps.lean](Moonlet/CoreOps.lean) |
| `matmul` | `sum` for `contract`, `keep` for the others | [CoreOps.lean](Moonlet/CoreOps.lean) |
| `softmax`, and any function of the cells along one axis, such as `top_k` | `whole` for `over`, `keep` for the others | [Along.lean](Moonlet/Along.lean), added without changing a theorem |

### The rest

| Theorem | About | Rules of SPEC |
|---|---|---|
| `load_sound` | `load` of a whole input, where each device reads its own piece | LD2 |
| `cut_sound` | a whole axis that is cut where it is read | O1, O2 |
| `allReduce_sound` | `all_reduce` without stages | AR1, AR2 |
| `allGather_sound` | `all_gather`, also of several digits of a level, with its `order` | AG1 – AG5, L6 |
| `assemble_eq` | the pieces determine the whole value | 2, N1, L2 |
| `program_sound` | all lines together | the above, and F7 |

[Examples.lean](Moonlet/Examples.lean) shows that rules are needed: programs that split a whole axis, forget a `+`, use a partial sum wrongly, or break AR2, AG3, AG5 or N1. `check` refuses each, and run anyway it gives another value than the undivided program. For L2 there is a cell that no device holds.

## What is not proved

- **Rounding.** Cells are elements of a commutative ring, such as the integers, where the order of a sum does not matter. With floating-point numbers it does.
- **That an instruction obeys its rules**, unless it is in the table above. The rules of an `op` line are a claim. In Examples.lean, a `softmax` that claims `keep` for every axis is accepted, and its values are wrong.
- **The Rust code.** The rules are written again in Lean (`check`). That `moonlet check` does the same is [compared](#compare-the-rules-with-moonlet-check), and not proved. Nothing here is about the compiler or a backend.
- **What you meant.** A program with `add` in place of `mul` keeps the rules. It computes its own undivided program, and that is the wrong one.
- **The order of the lines.** Lines run one after the other here. That `after` waits for enough (F5, F6, F8) is not proved, nor that a program ends.

These parts of SPEC are left out:

- padding and upper bounds, owners (`@d:k`), element types, loops, memories, `return` lines, several programs in a file
- the stages of `all_reduce`, and its `order=`: in a ring every order gives the same sum
- `load` of one entry of an input, `position`, and the instructions that the three rules cannot describe: `lookup`, `update`, `rename`, `unflatten`, `flatten`, `cut`, `join`, `pad`, `trim` and `rmsnorm_apply`
- `send`, `copy` and `switch_reduce`
- `chip` and `chip⟨4⟩` in one program: here they are different digits, so a level with a `split` line has to be written with its digits everywhere
- the rules about names, marks and the topology that do not change a value, such as F4, LD1, N4, N5, L5 and L8

## What the proof says about SPEC

The definitions had to be exact where SPEC is not. Each point is a choice made here, not a decision about the IR.

1. **Several digits.** Section 2 explains one digit at a time. With `/(node·chip)`, concatenating over `chip` alone does not give the whole value, and with `+a +b`, neither does adding over `a`. `Represents` in [Types.lean](Moonlet/Types.lean) says it for all digits at once.
2. **N1 and L2 for operands.** They must also hold for the splits in the brackets of an operand that is cut. SPEC states them for values. `moonlet check` applies both.
3. **An axis twice in `contract=`.** `contract=k,k` is refused here. SPEC does not mention it. `moonlet check` accepts it, and `moonlet run` computes the same as for `contract=k`.
4. **The same axis twice in a type (6.13)** is refused here. Cells are found by the names of the axes, so such a type has no meaning in this model. `moonlet check` only notes it, and `moonlet run` refuses it.
5. **Partial sums as operands (6.4, 6.11).** These are proved right: adding two values with the same `+`; multiplying by a value that is replicated over the digits of the `+`; `all_gather` of a value with `+`. SPEC allows the first two, with `linear`. It leaves the third open, and the verifier accepts it.
6. **An operand in several groups.** SPEC 1.5 allows an operand in more than one `linear` clause, as for `a · b + c`, where `c` belongs to `a` and to `b`. Here an operand is in one group at most (`apart` in [Ops.lean](Moonlet/Ops.lean)), so such an instruction is not covered.
7. **Not needed for right values:** AR1, and three parts of OP1. That one digit does not split different axes of two inputs follows from N1 for the operands and the result. A new axis can be longer than the one it replaces, or have the same name; `check` accepts both, and `moonlet check` refuses them (`newAxis` in Examples.lean).

## Check the proofs

Install Lean with [elan](https://github.com/leanprover/elan); the file `lean-toolchain` names the version. Then, in this folder:

```bash
lake build
```

It takes a few seconds and uses nothing besides Lean itself, not even its library mathlib. If it ends without an error, every proof has been checked. [Axioms.lean](Moonlet/Axioms.lean) also makes the build fail if a proof has a gap (`sorry`) or rests on more than the three standard axioms of Lean.

## Compare the rules with moonlet check

```bash
proofs/compare.sh            # 10000 programs; or proofs/compare.sh <seed> <number>
```

It makes random programs, most of them with a mistake, and asks `check` and `moonlet check`. They have the instructions of 3.3 that need only the axis rules, and instructions that the file defines. Both must refuse the same line. If they do not, it prints the program and ends with 1, unless it is one of the differences explained above: an axis twice in `contract=` or in a type, and a new axis that is longer than the old one or has its name. It also needs Rust and Python. What is left out above is not compared.

## Read the definitions

To compare the definitions with SPEC, read `Ty`, `Represents` and `assemble` in [Types.lean](Moonlet/Types.lean), `Op`, `Op.Obeys`, `OpRules` and `opType` in [Ops.lean](Moonlet/Ops.lean), the `…Type` and `…Pieces` definitions in [Rules.lean](Moonlet/Rules.lean), and `resultTypes` in [Program.lean](Moonlet/Program.lean). The rest are proofs, which Lean checks. [Sum.lean](Moonlet/Sum.lean) has the facts about sums that they use.
