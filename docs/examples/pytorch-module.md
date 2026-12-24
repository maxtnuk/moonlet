# A PyTorch module

This is a module, from [`mlp.py`](../../examples/llama-mlp/mlp.py):

```python
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

and the same as a model:

```console
$ cat examples/llama-mlp/mlp.logical.moonlet
mlp(x : {tok:6, hidden:4}, gate : {ffn:16, hidden}, up : {ffn, hidden}, down : {hidden, ffn}):
  wide = silu(x *[hidden] gate) * (x *[hidden] up)
  y = wide *[ffn] down
  return y
```

Is it really the same? A file says which weight is which input, [`translated.py`](../../examples/llama-mlp/translated.py):

```python
def example():
    return Mlp(), torch.randn(TOK, HIDDEN)


names = {"gate_proj.weight": "gate", "up_proj.weight": "up", "down_proj.weight": "down"}
```

and a script runs both with the same random numbers:

```bash
cd examples/llama-mlp
python ../../skills/pytorch-to-moonlet/scripts/check.py translated.py mlp.logical.moonlet
```

```text
seed 0: mlp = result: the same, largest difference 3.0e-08, largest cell 0.438
  gate and up exchanged: noticed
seed 0, small numbers: mlp = result: the same, largest difference 7.1e-14, largest cell 2.89e-07
seed 1: mlp = result: the same, largest difference 8.9e-08, largest cell 0.237
seed 2: mlp = result: the same, largest difference 3.0e-08, largest cell 0.28
the same as the module, for 3 seeds
```

It exchanges `gate` and `up`, which have the same shape, to see that such a mistake would be noticed. The small numbers show a wrong `eps`.

- You need `moonlet`, PyTorch and NumPy. A module of a library, such as a layer of a Hugging Face model, works in the same way: build it small, with random weights. No checkpoint is needed.
- The [list of operations](../../skills/pytorch-to-moonlet/operations.md) has PyTorch and the same as a model, in pairs. The [skill](../../skills/pytorch-to-moonlet/SKILL.md) around it is for an agent that does the translation.
- Next: [divide the model, and check your program for two devices](../pytorch.md).
