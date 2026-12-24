# Names of inputs and weights

[`moonlet follow`](../commands/follow.md) has to know which tensor of your program is which input of the plan. `moonlet.torch.Log` writes that down.

`Log(folder, model)` takes the weights, the buffers and the arguments of `forward` for the inputs, and what is returned for the results. `log.call(f, …)` does the same for a function. In a list or a dictionary the names are `xs.0` and `batch.ids`, and arguments without a name are `args.0`.

- **Only what the run reads** is in the log.
- **`names={own: system}`** is for other names. `{layer}` is any number: `"layers.{layer}.up.weight": "layers_up"` is `layers_up@0` for layer 0. A name that only one side has makes the answer `unclear`, and both sides are listed.
- **Axes** are found by their sizes, so a weight can be {out, in} or {in, out}. If two axes have the same size, the answer is `unclear` until you name them: `"up[ffn, hidden]"`. If two axes are one dimension of the tensor, `·` or `*` stands between them, the one that counts most first: `"q[heads·hd, hidden]"`.
- **A weight with several names** (tied) has the one that is in `names`, or else the first. If the system loads it as two inputs, the answer is `unclear`.
- **Results** are the returned tensors, in their order. If the system returns fewer, compute what it returns in a function, and use `log.call`.
- **One log is one call.** A second one is an error.
- **Single tensors.** `log.input("W", w, start=[2, 0])` says that `w` is the piece of the input `W` that begins at that cell. `start` and `axes=[…]` can be left out. `log.result(y)` says that `y` is the result. [`matmul.py`](../../examples/followed/matmul.py) is written like this.
- **Cells.** `Log(folder, cells=True)` also writes the cells of each input, as `rank<k>.<input>.npy`. With `--inputs`, the same folder as for `moonlet run`, they are compared with the whole inputs. They must be equal, also in the last digit. One that was not written makes the answer `unclear`.
