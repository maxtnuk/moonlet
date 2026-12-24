# Repeat a layer in Python, and use settings

Functions call each other as usual, also from other files. A function can be called with other axes than it was written with: the axes of the weights and shapes decide, and if they leave a choice, equal names do.

```python
class Net[hidden, ffn, layer](Params):
    layers: Stack[layer, Mlp[hidden, ffn]]


def net[tok, hidden, ffn, layer](x: {tok, hidden}, p: Net[hidden, ffn, layer], cfg: Config):
    for q in p.layers:
        x = block(x, q, cfg.causal)
    return x
```

`Stack` is one group of weights for each entry of an axis. The loop above stays a loop in the text: `x = repeat block over layer (x, p.layers)`. Its body has to be one call, with what goes from layer to layer first. `p.layers[:4]` are the first four layers.

## Settings

Every input without a shape or weights is a setting, such as `cfg` above. An `if`, a `for` and arithmetic with settings are done by `build`, so only their result is in the text. This also writes out layers one by one: `for i in range(len(p.layers)): x = block(x, p.layers[i])`.

A weight of the type `… | None` is only in the model if the model reads it. In [`examples/mixed.py`](../../crates/frontend/python/examples/mixed.py), one setting decides whether there are layers with experts.

## Layers that are ready

`moonlet.layers` has `norm`, `rope`, `attention`, `mlp` and `block`, and the weights `Attention`, `Mlp` and `Block`. `norm` and `block` have a setting `eps`, which is 1e-5 if you do not give it. `attention` and `block` need two more: `causal`, whether a token sees only those before it, and `scale`, the factor of the scores, which is `hd**-0.5` in most models. [`examples/llama.py`](../../crates/frontend/python/examples/llama.py) is all of Llama 3 in two dozen lines.
