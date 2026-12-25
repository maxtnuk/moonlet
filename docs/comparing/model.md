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


model = build(product, {"tok": 8, "a": 4, "b": 6, "c": 5})

if __name__ == "__main__":
    for name in ("two-products", "two-products-wrong"):
        plan = Plan.of(Path(f"examples/{name}.system.moonlet"))
        print(plan.same(model))
```

```console,wrap
$ python crates/frontend/python/examples/changed.py
same
different
  crates/frontend/python/examples/changed.py:16:9: chip:m2: matmul x[tok, a/chip], V2[a/chip, b] contract=a is not u of the model: it reads V2 here and V in the model
    | u = dot(x, V, over=a)
    |     ^^^^^^^^^^^^^^^^^
    help: the result does not depend on V, and in the model it does
  note: chip:m2 is in line 12 of examples/two-products-wrong.system.moonlet
```

Both plans keep all rules, and nothing in them looks wrong. The second one takes the product with `V2` for the result. The answer names it in the Python code of the model, and in the note the line of the plan:

```console
$ python -c '
> from pathlib import Path
> from moonlet.model import Plan
> from moonlet.view import show
> names = "two-products", "two-products-wrong"
> show({n: Plan.of(Path(f"examples/{n}.system.moonlet")) for n in names}, "products.html")'
```

<!-- page: products.html at step 4 -->

- **step 3**: `chip:m3` reads `u` in the first plan.
- **step 4**: `chip:m3` of the second plan reads `v`. Nothing reads its `u`, for which `nvswitch:ar1` communicated at **step 2**.

What to know about the answers:

- **The plan can be divided in another way** than you would divide it. A result can stay in pieces: the answer is `same` if they are together the value of the model, and a note says so.
- **A plan can compute a part of an axis at a time**, such as some tokens, and join the results, or add them if the axis is summed. The answer is `same` if every part is there once and nothing in between mixes the entries of that axis. This also holds if the devices divide the same axis. The parts can be the rounds of a loop, as `--loops` writes them, if the loop carries nothing from one round to the next.
- **`different`** comes with the first line that computes something that the model does not, its place in the model, and why the result cannot be the same: another input, or another `eps` or axis in the same instruction. Also a result that has its axes in another order is different.
- **`unclear`** means that nothing can be said, with the reason. A plan that computes in another way than the model, such as (a + b) + c for a + (b + c), can still give the same: the answer names the first line that the model does not have. Only `same` is true, so an `assert` fails.
- **It does not see** a mistake in reading the model, a kernel that computes something else than its instruction says, or rounding.
