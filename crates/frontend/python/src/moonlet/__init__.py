"""Write a model as Python functions over named axes, and get a logical program.

- `moonlet.ops`: the operations, such as `dot` and `softmax`
- `moonlet.weights`: `Params` and `Stack`, for classes of weights
- `moonlet.dtypes`: element types, such as `bf16`
- `moonlet.layers`: layers that are ready
- `moonlet.model`: `build`, which writes the program, and can compile it for several devices
- `moonlet.running`: devices that stay, which `System.start` makes
- `moonlet.errors`: what `build` says about mistakes

The functions of a model are never run. `build` reads their source and evaluates it, so functions, names and loops over
layers are still there in the text that comes out.
"""

from . import dtypes, errors, layers, model, ops, running, weights

__all__ = ["dtypes", "errors", "layers", "model", "ops", "running", "weights"]
