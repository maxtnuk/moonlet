# Compile for several devices from Python

`compile` divides the model as a [placement](../placements.md) says over the devices of a topology. This is [`examples/two_chips.py`](../../crates/frontend/python/examples/two_chips.py):

```python
"""The model of mlp.py for two chips, each with half of ffn."""

from mlp import mlp

from moonlet.model import build

TOPOLOGY = """\
level chip device
level node = chip × 2  nvswitch bw=900
"""

PLACEMENT = """\
place mlp on G:
  chip: ffn
"""

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    print(model.compile(TOPOLOGY, PLACEMENT).text, end="")
```

`mlp` is the function in [`mlp.py`](../../crates/frontend/python/examples/mlp.py), as in [Models in Python](../python.md). To run the result for the devices, see [Run a model for every token](run.md).

The result is a `System`, the same file that `moonlet compile` writes. It has the `text`, `save(path)`, `warnings` and `gathers`, which says what the compiler [gathers by itself](../placements/gathering.md) and how many bytes that is.

- For a topology or placement in a file, give a `Path`. The `use` lines of a placement are not followed.
- Without a placement, every device computes everything.
- The result is [compared with the model](../commands/compile.md#the-result-is-compared-with-the-model). If it computes something else, which is a mistake of the compiler, `compile` raises `RuntimeError`. `compare=False` leaves this out.
