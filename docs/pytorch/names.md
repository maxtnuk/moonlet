# Name the inputs and weights

`plan.follow` has to know which tensor of your program is which input of the plan. If a weight is called `gate_proj.weight` in PyTorch and `gate` in the plan, the `Recorder` gets both names:

```text
names = {"gate_proj.weight": "gate", "q_proj.weight": "q[head·hd, hidden]"}
Recorder("run/right", layer, names=names, cells=True)
```

The names are written into the recording, so to change them, [record the run](record.md) again. The names of the plan are those of the inputs of your model: `x`, `gate`, `up` and `down` in [`plan.py`](../../examples/llama-mlp/plan.py). A weight `up` in [a group](../models/groups.md) `p` is `p_up`.

`Recorder(folder, model)` takes the weights, the buffers and the arguments of `forward` for the inputs, and what is returned for the results. `rec.call(f, …)` does the same for a function. In a list or a dictionary the names are `xs.0` and `batch.ids`, and arguments without a name are `args.0`.

- **Only what the run reads** is in the recording.
- **`names={own: plan}`.** `{layer}` is any number: `"layers.{layer}.up.weight": "p_layers_up"` is the weight `up` in `p.layers` of each layer. A name that only one side has makes the answer `unclear`, and both sides are listed.
- **Axes** are found by their sizes, so a weight can be {out, in} or {in, out}. If two axes have the same size, the answer is `unclear` until you name them: `"up[ffn, hidden]"`. **The sizes are those of the piece on a rank:** if `hidden` is 16, and two ranks divide an `ffn` of 32, both are 16. If two axes are one dimension of the tensor, `·` or `*` stands between them, the one that counts most first: `"q[head·hd, hidden]"`.
- **A weight with several names** (tied) has the one that is in `names`, or else the first. If the plan loads it as two inputs, the answer is `unclear`.
- **Results** are the returned tensors, in their order. If the plan returns fewer, compute what it returns in a function, and use `rec.call`.
- **Single tensors.** `rec.input("W", w, start=[2, 0])` says that `w` is the piece of the input `W` that begins at that cell. `start`, `whole=[…]` for the shape of all of `W`, and `axes=[…]` can be left out. Say it before the call, and before your program cuts the tensor. `rec.result(y)` says that `y` is the result. [`matmul.py`](../../examples/followed/matmul.py) is written like this.

Whether each rank has the right cells of an input is another question: [Check the pieces of the weights](weights.md).

Next: [Read the answer of a comparison](answers.md).
