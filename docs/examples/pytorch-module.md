# A PyTorch module

This is a module, from [`mlp.py`](../../examples/llama-mlp/mlp.py):

```python
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

and the same as a model:

```python
# nn.Linear keeps its weight as {out, in}, so gate is {ffn, hidden}
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)
```

- **Weights are inputs,** like `x`. The model has no layers with weights inside, such as `self.gate_proj`.
- **`dot(x, gate, over=hidden)`** is what `nn.Linear` computes without a bias.

## Is it really the same?

`mlp.py` made a module with random weights and an input, ran it, and saved the weights, the input and the result as files of NumPy. The model gets the same numbers:

```python
    # examples/llama-mlp/mlp.py wrote these with PyTorch
    saved = Path("examples/llama-mlp")
    names = ("x", "gate", "up", "down")
    x, gate, up, down = (np.load(saved / f"inputs/{n}.npy") for n in names)
    expected = np.load(saved / "expected.npy")

    with placement.compile().start(down=down) as devices:
        y = np.asarray(devices.run(x=x, gate=gate, up=up))
        print("the same as the module:", np.allclose(y, expected, atol=1e-6))

        # a mistake that no shape shows: gate and up exchanged
        y = np.asarray(devices.run(x=x, gate=up, up=gate))
        print("with gate and up exchanged:", np.allclose(y, expected, atol=1e-6))
```

It prints:

<!-- run:
cp crates/frontend/python/examples/pytorch_module.py .
python pytorch_module.py
-->
```console
the same as the module: True
with gate and up exchanged: False
```

The second run gives `gate` and `up` the wrong way round. They have the same shape, so nothing fails, but the result is another one. So the comparison would notice such a mistake in the model.

The model is already divided over two chips here, with `{"chip": "ffn"}`. The result is that of the whole module.

## With your own module

- **Build it small, with random weights.** No checkpoint is needed. This also works for a module of a library, such as a layer of a Hugging Face model.
- **Give the tensors to `start` and `run`** as arrays of NumPy: `gate=module.gate_proj.weight.detach().numpy()`.
- **Compare several inputs, also small numbers.** A wrong `eps` shows only there. A [script](../../skills/pytorch-to-moonlet/SKILL.md) does this for you, and exchanges all inputs of the same shape. It needs PyTorch, and reads the model from the file that `model.save` writes.
- The [list of operations](../../skills/pytorch-to-moonlet/operations.md) has PyTorch and the same as the text of a model, in pairs. [All operations](../models/operations.md) has their names in Python too.

Next: [find a sum that a PyTorch program forgot](missing-all-reduce.md), or [check your own program for two devices](../pytorch.md).

Try it: `python crates/frontend/python/examples/pytorch_module.py`, [the whole file](../../crates/frontend/python/examples/pytorch_module.py)
