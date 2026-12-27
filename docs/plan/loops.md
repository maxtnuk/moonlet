# Loops over pieces

> **Provisional:** loops in a plan [may change or go away](../../SPEC-PROVISIONAL.md#4-loops).

A value can be too large for a small memory. A loop then goes through its pieces. [`matmul-4-cores-rounds.system.moonlet`](../../examples/matmul-4-cores-rounds.system.moonlet) multiplies an `x` that is four times as long, with the same `scratch` as [the one without a loop](memory.md):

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

A core needs as much `scratch` as [without the loop](memory.md), 425984 bytes:

```console
$ moonlet check --memory examples/matmul-4-cores-rounds.system.moonlet
examples/matmul-4-cores-rounds.system.moonlet: 8 instructions, 0 violations, 0 notes
  memory dram: 4194304 of 17179869184 bytes at noc:ar1 (line 17): product.p 4 × 524288, product 4 × 524288
  memory scratch: 425984 of 524288 bytes at core:m1 (line 14): W.s 262144, product.s 131072, x.s 32768
{"files": 1, "instrs": 8, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

`moonlet show` has the lines of one round between two rules. `tok:64(256)` is the piece of a round, and `h:128(512)` that of a core. On [the page of the plan](page.md), every round is there, with the colour of its piece:

```console
$ python -c '
> from pathlib import Path
> from moonlet.model import Plan
> Plan.of(Path("examples/matmul-4-cores-rounds.system.moonlet")).show("scratch-rounds.html")'
```

<!-- page: scratch-rounds.html at step 5 -->

- **step 5** and **step 8** are `core:m1` in the first two rounds. Both have the same amount in the scratch: a round uses the room of the one before, and only `W` stays.
- **step 9**: `core:cp3` copies the piece of the second round to the dram, where the result grows with every round.

Such a file can be written by hand and checked. `moonlet run` and `same` do the rounds one after the other ([more](../running/memories.md#loops-over-pieces-and-tokens)). `moonlet compile` does not write one like this yet, but for the tools a loop with [a value for each token](../placements/loops.md#over-tokens) is of the same kind. The rules are in [SPEC-PROVISIONAL 4](../../SPEC-PROVISIONAL.md#4-loops).
