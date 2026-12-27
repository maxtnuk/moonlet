"""Plan how a model is divided over devices, see it, and check that PyTorch code does the same.

- `moonlet.ops`: the operations, such as `dot` and `softmax`
- `moonlet.weights`: `Params` and `Stack`, for classes of weights
- `moonlet.dtypes`: element types, such as `bf16`
- `moonlet.layers`: layers that are ready
- `moonlet.model`: `Model`, a function with the sizes of its axes
- `moonlet.topology`: `Topology`, the devices
- `moonlet.placement`: `Placement`, which divides a model over them, and whose `compile` makes the plan
- `moonlet.cost`: `estimate`, how long a plan would take
- `moonlet.view`: `show`, a page with several plans, or with a run of a PyTorch program
- `moonlet.running`: devices that stay, which `Plan.start` makes
- `moonlet.errors`: what `Model` says about mistakes

The functions of a model are never run. `Model` reads their source and evaluates it, so functions, names and loops over
layers are still there in the text that comes out.

`Model` needs Python 3.14. `moonlet.torch`, `Plan.of`, `Plan.follow` and `moonlet.view.show` also work with 3.12 and 3.13, where PyTorch may run.
"""

import sys as _sys

from . import _words, dtypes, errors, model, running, view

if _sys.version_info >= (3, 14):
    from . import _names, cost, layers, ops, placement, topology, weights

    _modules = (model, placement, topology, ops, weights, dtypes, layers, view, cost, errors, running)
    for _m in (_sys.modules[__name__], *_modules):
        _names.say_where(_m, _modules, ops._no_name if _m is ops else None)

else:

    def __getattr__(name):
        if name in __all__:
            raise AttributeError(f"moonlet.{name}: {_words.needs_new_python()}")
        raise AttributeError(f"module `{__name__}` has no attribute `{name}`")


__all__ = ["cost", "dtypes", "errors", "layers", "model", "ops", "placement", "running", "topology", "view", "weights"]
