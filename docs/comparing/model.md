# Compare a plan with its model

With the placement of a model, `moonlet same` needs no inputs. It runs nothing, so it also works for a model that is too large to run here. It leaves out what only moves pieces, writes out what is left as expressions over the inputs, and compares them with those of the model that the placement names:

```console
$ moonlet same examples/two-products.place.moonlet examples/two-products.system.moonlet
same
$ moonlet same examples/two-products.place.moonlet examples/two-products-wrong.system.moonlet
different
examples/two-products.logical.moonlet:6:12: chip:m3: matmul v[tok, b], W[b, c] contract=b is not product of the model: it reads v here and u in the model
  | return u *[b] W
  |          ^
```

- **The plan can be divided in another way** than the placement says. Only the model and its function are taken from there. A result can stay in pieces: the answer is `same` if they are together the value of the model, and a line below says so.
- **`different`** comes with the first line that computes something that the model does not, and with its place in the model. Also a result that has its axes in another order is different.
- **`unclear`** means that nothing can be said, with the reason. The exit code is 0 only for `same`.
- **It does not see** a mistake in reading the model, a kernel that computes something else than its instruction says, or rounding. An expression that is equal only by a law of arithmetic, such as (a + b) + c and a + (b + c), is `different`.
