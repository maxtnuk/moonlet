"""Write a model as Python functions over named axes, and get a logical program.

- `moonlet.ops`: the operations, such as `dot` and `softmax`
- `moonlet.weights`: `Params` and `Stack`, for classes of weights
- `moonlet.dtypes`: element types, such as `bf16`
- `moonlet.layers`: layers that are ready
- `moonlet.model`: `build`, which writes the program
- `moonlet.topology`: `Topology`, the devices
- `moonlet.placement`: `Placement`, which divides a model over them, and `compile`
- `moonlet.cost`: `estimate`, how long a plan would take
- `moonlet.view`: `show`, a page with several plans, or with a run of a PyTorch program
- `moonlet.running`: devices that stay, which `Plan.start` makes
- `moonlet.errors`: what `build` says about mistakes

The functions of a model are never run. `build` reads their source and evaluates it, so functions, names and loops over
layers are still there in the text that comes out.
"""

from . import cost, dtypes, errors, layers, model, ops, placement, running, topology, view, weights

__all__ = ["cost", "dtypes", "errors", "layers", "model", "ops", "placement", "running", "topology", "view", "weights"]
