# Compare a plan with its model

With the folder of a model, and of its topology and placement, `moonlet same` needs no inputs. It runs nothing, so it also works for a model that is too large to run here. It leaves out what only moves pieces, writes out what is left as expressions over the inputs, and compares them with those of the model:

```console,wrap
$ moonlet same examples/two-products examples/two-products.system.moonlet
examples/two-products: model product, topology two-chips, placement two-chips
same
$ moonlet same examples/two-products examples/two-products-wrong.system.moonlet
examples/two-products: model product, topology two-chips, placement two-chips
different
examples/two-products/product.logical.moonlet:6:12: chip:m3: matmul v[tok, b], W[b, c] contract=b is not product of the model: it reads v here and u in the model
  | return u *[b] W
  |          ^
  help: the result does not depend on V, and in the model it does
```

Both plans run, and nothing in them looks wrong. The mistake is in what the last product reads:

```console
$ moonlet show examples/two-products.system.moonlet examples/two-products-wrong.system.moonlet --html products.html
products.html: open it in a browser
```

<!-- page: products.html at step 4 -->

- **step 3**: `chip:m3` reads `u` in the first plan.
- **step 4**: `chip:m3` of the second plan reads `v`. Nothing reads its `u`, for which `nvswitch:ar1` communicated at **step 2**.

What to know about the answers:

- **The plan can be divided in another way** than the placement says. Only the model and its function are taken from there. A result can stay in pieces: the answer is `same` if they are together the value of the model, and a line below says so.
- **A plan can compute a part of an axis at a time**, such as some tokens, and join the results, or add them if the axis is summed. The answer is `same` if every part is there once and nothing in between mixes the entries of that axis. This also holds if the devices divide the same axis. The parts can be the rounds of a loop, as `--loops` writes them, if the loop carries nothing from one round to the next.
- **`different`** comes with the first line that computes something that the model does not, its place in the model, and why the result cannot be the same: another input, or another `eps` or axis in the same instruction. Also a result that has its axes in another order is different.
- **`unclear`** means that nothing can be said, with the reason. A plan that computes in another way than the model, such as (a + b) + c for a + (b + c), can still give the same: the answer names the first line that the model does not have, and a command that runs both. The exit code is 0 only for `same`.
- **It does not see** a mistake in reading the model, a kernel that computes something else than its instruction says, or rounding.
