# Compare a plan with instructions of your own

An `op` line ([SPEC 1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)) says what an instruction does with axes, and not what it computes. In [`two-products-in-one.system.moonlet`](../../examples/two-products-in-one.system.moonlet), `chain` does the work of two `matmul`. `Plan.same` and `moonlet same` answer `unclear` for it. The command can go on with `--assume`:

```console,wrap
$ moonlet same examples/two-products examples/two-products-in-one.system.moonlet
examples/two-products: model product, topology two-chips, placement two-chips
unclear
examples/two-products-in-one.system.moonlet: chip:c1: nothing says what chain computes. The model does not have it
  help: if its result has the name of a value of the model, --assume chain takes it for that value and compares the rest
$ moonlet same examples/two-products examples/two-products-in-one.system.moonlet --assume chain
examples/two-products: model product, topology two-chips, placement two-chips
same, if this is what these instructions compute, which was not checked:

chain at chip:c1
  chain(x, V, W):
    return x *[a] V *[b] W
```

`--assume` takes the result of the instruction for the value of the model that has the same name, here the one that is returned. The rest is compared, and the function is what the model computes from the operands to there. **Compare it with your kernel**: nothing else does. `--assume` can be given several times.

If the model needs something for this value that the instruction does not read, the answer is `different`. It is `unclear` if the same instruction would have to compute two things, for example because `k` and `v` are exchanged in one layer.
