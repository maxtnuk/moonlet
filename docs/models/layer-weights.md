# Give each layer its weights

A model with a `Stack` has an input for each layer, and not one with all layers. In Python its name ends with the number of the layer: `p.layers.up@0`.

If your weights are stacked in one array, with the layer as the first axis, take it apart. This is for the model of [Repeat a layer](layers.md):

```python
def of_layers(name, stacked):
    """An input for each layer: the axis of the layers is the first one of the array."""
    return {f"{name}@{layer}": weight for layer, weight in enumerate(stacked)}
```

```python
    plan = Placement(model, chips, {"chip": "ffn"}).compile()
    with plan.start(first | of_layers("p.layers.up", up) | of_layers("p.layers.down", down)) as devices:
        y = np.asarray(devices.run(x=x))
```

Is `y` what the same layers give in NumPy, where nothing is divided?

<!-- run: python crates/frontend/python/examples/layer_weights.py -->
```console
True
```

`first` has the weights of the layer before the loop, `p.first.up` and `p.first.down`. A name that is wrong is an error, which lists all right ones. From a `state_dict` of PyTorch, it is a line for each weight. An `nn.Linear` has its weight as `{out, in}`, so `.T` turns it around:

```text
{f"p.layers.up@{i}": state[f"layers.{i}.up.weight"].numpy().T for i in range(3)}
```

## Files

`moonlet run --inputs` reads the weights of the layers from these files. Without `.npy`, these are also their names in a plan:

| In the model | Files |
|---|---|
| `f(x : {h}, w : {layer:4, h})` | `w.npy`, with all layers |
| `f(x : {h}, p : W over layer)`, and `W` has `w : {h}` | `p_w@0.npy` to `p_w@3.npy`, one for each layer |

`w.npy` always has all layers, also if the model repeats only some. With layers in layers, the outer layer is the number after `@`: `p_w_l1@0.npy` is layer 1 inside of layer 0.

Try it: `python crates/frontend/python/examples/layer_weights.py`, [the whole file](../../crates/frontend/python/examples/layer_weights.py)
