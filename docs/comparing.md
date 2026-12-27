# Check that a plan still computes the same

You changed a plan, [by hand](plan/change.md) or with a program, to make it faster. Does it still compute what the model says?

```text
plan = Plan.of(Path("changed.system.moonlet"))
assert plan.same(model)
```

- **`Plan.of`** reads the plan, and looks whether every line keeps the [rules](../SPEC.md#3-rules). If not, it raises `ModelError`, with the line and the name of the rule.
- **`plan.same(model)`** says whether the plan computes what the model says. Nothing is run: [it follows from the text](comparing/model.md), for all inputs.

In this one, `m2` does not wait for the line that loads what it reads. `Plan.of` raises:

<!-- run:
python -c '
from pathlib import Path
from moonlet.model import Plan
text = Path("examples/two-products.system.moonlet").read_text()
Plan.of(text.replace("after(chip:ld1, chip:ld3)", "after(chip:ld1)"))' 2>&1 | tail -4
-->
```console,wrap
<plan>:12:3: F8: this line reads `V2`, but does not wait for `chip:ld3`, which makes it
  | chip:m2: matmul x[tok, a/chip], V2[a/chip, b] contract=a → v.p : {tok:8, b:6} f64 +chip  after(chip:ld1)
  | ^^^^^^^
  help: write `after(chip:ld1, chip:ld3)`
```

A plan that `placement.compile()` has made is [compared with the model](commands/compile.md#the-result-is-compared-with-the-model) already.

| You have | Read |
|---|---|
| the model in Python | [Compare a plan with its model](comparing/model.md) |
| two plans, and the model | the same, for each of them: if both compute what the model says, they compute the same |
| only the plan before the change | [Compare two plans by running them](commands/same-plans.md), with a command. That is no proof |
| a plan with instructions of your own | [Compare a plan with instructions of your own](comparing/model.md#instructions-of-your-own) |
| a program in PyTorch | [Check a PyTorch layer, step by step](pytorch.md) |
