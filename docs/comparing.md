# Check that a plan still computes the same

You changed a plan, by hand or with a program, to make it faster. Does it still compute the same? `moonlet same` says so in two ways:

| You have | Write | The answer |
|---|---|---|
| the folder with the model and its placement | `moonlet same my-model changed.system.moonlet` | [It follows from the text](comparing/model.md), and nothing is run. It holds for all inputs, and says nothing about rounding |
| only the plan before the change | `moonlet same before.system.moonlet changed.system.moonlet --random 1` | [Both are run](comparing/plans.md) with the same inputs. It holds for these inputs |

```console
$ moonlet same examples/two-products examples/two-products.system.moonlet
examples/two-products: model product, topology two-chips, placement two-chips
same
$ moonlet same examples/two-products.system.moonlet examples/two-products-wrong.system.moonlet --random 1 | head -1
seed 1: different
```

If you have both, the first one says more. A plan that `moonlet compile` has written is [compared with the model](commands/compile.md#the-result-is-compared-with-the-model) already.

A program in PyTorch is compared with a plan by [`moonlet follow`](pytorch.md).
