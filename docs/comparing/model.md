# Compare a plan with its model

`Plan.same` needs no inputs. It runs nothing, so it also works for a model that is too large to run here. It leaves out what only moves pieces, writes out what is left as expressions over the inputs, and compares them with those of the model. Here with two plans that were written by hand:

```python
def product[tok, a, b, c](
    x: {tok, a} @ f64,
    V: {a, b} @ f64,
    V2: {a, b} @ f64,
    W: {b, c} @ f64,
) -> {tok, c}:
    u = dot(x, V, over=a)
    return dot(u, W, over=b)


model = Model(product, {"tok": 8, "a": 4, "b": 6, "c": 5})

if __name__ == "__main__":
    for name in ("two-products", "two-products-wrong"):
        plan = Plan.of(Path(f"examples/{name}.system.moonlet"))
        print(plan.same(model))
```

It prints:

<!-- run: python crates/frontend/python/examples/changed.py -->
```console,wrap
same
different
  crates/frontend/python/examples/changed.py:16:9: chip:m2: matmul x[tok, a/chip], V2[a/chip, b] contract=a is not u of the model: it reads V2 here and V in the model
    | u = dot(x, V, over=a)
    |     ^^^^^^^^^^^^^^^^^
    help: the result does not depend on V, and in the model it does
  note: chip:m2 is in line 12 of examples/two-products-wrong.system.moonlet
```

Both plans keep all rules, and nothing in them looks wrong. The second one takes the product with `V2` for the result. The answer names it in the Python code of the model, and in the note the line of the plan. Both plans on one page:

<!-- run:
python -c '
from pathlib import Path
from moonlet.model import Plan
from moonlet.view import show
names = "two-products", "two-products-wrong"
show({n: Plan.of(Path(f"examples/{n}.system.moonlet")) for n in names}, "products.html")'
-->

<!-- page: products.html at step 3 -->

- **step 2**: in both plans, `nvswitch:ar1` adds up `u` and `nvswitch:ar2` adds up `v`.
- **step 3**: `chip:m3` reads `u` in the first plan, and `v` in the second one. There, nothing reads the `u` for which the chips communicated.

What to know about the answers:

- **The plan can be divided in another way** than you would divide it. A result can stay in pieces: the answer is `same` if they are together the value of the model, and a note says so.
- **A plan can be written in another way**, such as in parts that are joined, or as a loop: [When `plan.same` says `same`](forms.md).
- **`different`** comes with the first line that computes something that the model does not, its place in the model, and why the result cannot be the same: another input, or another `eps` or axis in the same instruction. Also a result that has its axes in another order is different.
- **`unclear`** means that nothing can be said, with the reason. A plan that computes in another way than the model, such as (a + b) + c for a + (b + c), can still give the same: the answer names the first line that the model does not have. Only `same` is true, so an `assert` fails.
- **It does not see** a mistake in reading the model, a kernel that computes something else than its instruction says, or rounding.

## Instructions of your own

An `op` line ([SPEC-PROVISIONAL 3](../../SPEC-PROVISIONAL.md#3-instructions-that-a-file-defines)) says what an instruction does with axes, and not what it computes. In [`two-products-in-one.system.moonlet`](../../examples/two-products-in-one.system.moonlet), `chain` does the work of two `matmul`. `Plan.same` and `moonlet same` answer `unclear` for it:

<!-- run: moonlet same examples/two-products examples/two-products-in-one.system.moonlet 2>&1 | tail -n +2 -->
```console,wrap
unclear
examples/two-products-in-one.system.moonlet: chip:c1: nothing says what `chain` computes. The model does not have it
  help: if its result has the name of a value of the model, --assume chain takes it for that value and compares the rest
```

The command can go on with `--assume chain`:

<!-- run: moonlet same examples/two-products examples/two-products-in-one.system.moonlet --assume chain 2>&1 | tail -n +2 -->
```console,wrap
same, if this is what these instructions compute, which was not checked:

chain at chip:c1
  chain(x, V, W):
    return x *[a] V *[b] W
```

`--assume` takes the result of the instruction for the value of the model that has the same name, here the one that is returned. The rest is compared, and the function is what the model computes from the operands to there. **Compare it with your kernel**: nothing else does. `--assume` can be given several times.

If the model needs something for this value that the instruction does not read, the answer is `different`. It is `unclear` if the same instruction would have to compute two things, for example because `k` and `v` are exchanged in one layer.

Try it: `python crates/frontend/python/examples/changed.py`, [the whole file](../../crates/frontend/python/examples/changed.py)
