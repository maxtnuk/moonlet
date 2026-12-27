# Change a plan by hand

A plan is a text with one step in each line, so you can change what the compiler wrote. First look whether [a line of the placement](../placements/lines.md) says what you want. It stays when a size or the devices change, and a change by hand has to be made again.

This model has two branches, and each ends with a sum over `ffn`, which the chips divide:

```python
    a = dot(silu(dot(x, a_up, over=hidden)), a_down, over=ffn)
    b = dot(silu(dot(x, b_up, over=hidden)), b_down, over=ffn)
    return a + b


model = Model(both, {"tok": 8, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "ffn"})
```

The compiler [adds up a partial sum where it is made](../placements/communication.md), so there are two `all_reduce`. One is enough: each chip can add its parts of `a` and `b`, and then the chips add up the results. No line of a placement says that.

## 1. Save it

```python
    placement.compile().save("both.system.moonlet")
```

<!-- run:
cp crates/frontend/python/examples/{two_branches,changed_by_hand}.py .
python two_branches.py
-->

## 2. Change the lines

Open the file in an editor. These three lines, with others between them,

<!-- run: grep -E 'ar1|ar2' both.system.moonlet -->
```console,wrap
  nvswitch:ar1: all_reduce a.p group=chip op=sum order=[0 1] → a : {tok:8, hidden:4} f32 ^  after(chip:m2)
  nvswitch:ar2: all_reduce b.p group=chip op=sum order=[0 1] → b : {tok:8, hidden:4} f32 ^  after(chip:m4)
  chip:e3: add a[tok, hidden], b[tok, hidden] → both : {tok:8, hidden:4} f32 ^  after(nvswitch:ar1, nvswitch:ar2)
```

become two:

<!-- run:
sed -i -e '/ar1: all_reduce/d' -e '/ar2: all_reduce/d' \
  -e 's/e3: add .*/e3: add a.p[tok, hidden], b.p[tok, hidden] → both.p : {tok:8, hidden:4} f32 +chip  after(chip:m2, chip:m4)/' \
  -e '/e3: add/a\  nvswitch:ar1: all_reduce both.p group=chip op=sum order=[0 1] → both : {tok:8, hidden:4} f32 ^  after(chip:e3)' both.system.moonlet
grep -E 'e3: |ar1: ' both.system.moonlet
-->
```console,wrap
  chip:e3: add a.p[tok, hidden], b.p[tok, hidden] → both.p : {tok:8, hidden:4} f32 +chip  after(chip:m2, chip:m4)
  nvswitch:ar1: all_reduce both.p group=chip op=sum order=[0 1] → both : {tok:8, hidden:4} f32 ^  after(chip:e3)
```

`e3` now reads the parts, `a.p` and `b.p`, so its result is a part too, `both.p` with the mark `+chip`. It waits for the lines that make them, `m2` and `m4`. [The text of a plan](../files/plan.md) explains each part of a line.

## 3. Read it and compare it

```python
    changed = Plan.of(Path("both.system.moonlet"))
    print(changed.same(model))
    print(changed)
```

<!-- run: python changed_by_hand.py -->
```console
same
2 chips, all do the same
  each has   x: tok 8, hidden 4, f32
             a_up: hidden 4, ffn 8 of 16, f32
             a_down: ffn 8 of 16, hidden 4, f32
             b_up: hidden 4, ffn 8 of 16, f32
             b_down: ffn 8 of 16, hidden 4, f32
  computes   dot ×4, silu ×2, add
  sends      all_reduce of both, 128 bytes
```

- **`Plan.of`** checks that every line keeps the [rules](../../SPEC.md#3-rules).
- **`same`** proves that the plan still computes what the model says, for all inputs. Nothing is run.
- **`print`** shows that one `all_reduce` is left, with half of the bytes.

`changed` is a plan like any other: `changed.start` [runs it](../running.md). All of this needs only the Python package, and not the command `moonlet`.

## 4. See both

```python
    show({"compiled": placement.compile(), "changed": changed}, "by-hand.html")
```

<!-- page: by-hand.html at step 7 -->

- **step 4**: in the compiled plan, `nvswitch:ar1` adds up `a`, while the chips begin with the other branch. In the changed one, nothing is sent yet.
- **step 7**: the compiled plan adds up `b` with `nvswitch:ar2`. In the changed one, `chip:e3` adds the two parts that a chip has.
- **step 8**: `nvswitch:ar1` of the changed plan adds up `both`. It is the only time that the chips send something.

## If a line is forgotten

Without the new `all_reduce`, and with `return both.p`, `Plan.of` raises `ModelError`, with the line to add:

<!-- run:
sed -e '/ar1: all_reduce/d' -e 's/return both/return both.p/' both.system.moonlet > forgotten.system.moonlet
python -c '
from pathlib import Path
from moonlet.model import Plan
Plan.of(Path("forgotten.system.moonlet"))' 2>&1 | tail -n 4
-->
```console,wrap
forgotten.system.moonlet:18:3: RT4: the returned value `both.p` is still a partial sum over `chip` where `chip:e3` makes it: `{tok:8, hidden:4} f32 +chip`
  | return both.p
  | ^^^^^^^^^^^^^
  help: add the line `nvswitch:ar1: all_reduce both.p group=chip op=sum order=[0 1] → both : {tok:8, hidden:4} f32 ^  after(chip:e3)` before it, and return `both`
```

## Only `same` is a yes

Plans can keep all rules and compute something else. Here `m4` reads `b_dot`, the value before the `silu`, and not `b_silu`. Both have the same type, so `Plan.of` has nothing to say, and `same` answers:

<!-- run:
sed -e 's/matmul b_silu/matmul b_dot/' both.system.moonlet > wrong.system.moonlet
python -c '
from pathlib import Path
from moonlet.model import Plan
from two_branches import model
print(Plan.of(Path("wrong.system.moonlet")).same(model))'
-->
```console,wrap
unclear
  two_branches.py:17:9: chip:m4: matmul b_dot[tok, ffn/chip], b_down[ffn/chip, hidden] contract=ffn is not b of the model: it reads b_dot here and b_silu in the model
    | b = dot(silu(dot(x, b_up, over=hidden)), b_down, over=ffn)
    |     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    help: nothing proves that the result is another one: it can be computed in another way
  note: chip:m4 is in line 16 of wrong.system.moonlet
```

This plan is wrong, and the answer is not `different`: that is only said [if it is certain](../comparing/forms.md#another-expression). **`unclear` does not mean that the plan is right.** Look at the line that it names. In `assert changed.same(model)`, only `same` passes.

## Your file is kept

If the program of step 1 runs again, `save` finds a file that is not its plan. It raises `FileExistsError` and leaves the file as it is:

<!-- run: python two_branches.py 2>&1 | tail -n 2 -->
```console,wrap
FileExistsError: `both.system.moonlet` is there already, and is not this plan. Somebody may have changed it by hand
  help: read it with `Plan.of(Path('both.system.moonlet'))`, save this plan under another name, or replace the file with `overwrite=True`
```

`save("both.system.moonlet", overwrite=True)` replaces it. A file with the same plan is no error.
