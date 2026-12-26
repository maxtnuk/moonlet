"""Plan how a model is divided over devices, see it, and check that PyTorch code does the same.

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

Models need Python 3.14. `moonlet.torch`, `Plan.of`, `Plan.follow` and `moonlet.view.show` also work with 3.12 and 3.13, where PyTorch may run.
"""

import sys as _sys

from . import dtypes, errors, model, running, view

if _sys.version_info >= (3, 14):
    import dis as _dis

    from . import cost, layers, ops, placement, topology, weights

    def __getattr__(name):
        modules = (model, placement, topology, ops, weights, dtypes, layers, view, cost, errors)
        where = next((m.__name__ for m in modules if name in m.__all__), None)
        caller = _sys._getframe(1)
        # Python replaces the text of an AttributeError in an import by its own, which would be to import the module placement for Placement
        if where and _dis.opname[caller.f_code.co_code[caller.f_lasti]] == "IMPORT_FROM":
            help = f"from {where} import {name}"
            # an import stops at its first name, and the others are asked for in the same line
            if name in ("build", "Placement", "compile", "Topology"):
                first = (
                    "from moonlet.model import build",
                    "from moonlet.placement import Placement, compile",
                    "from moonlet.topology import Topology",
                )
                help = f"write {'; '.join(first)}"
            raise ImportError(f"{name} is not in moonlet itself, but in {where}\n  help: {help}", name=name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}", name=name)

else:

    def __getattr__(name):
        if name in __all__:
            raise AttributeError(f"moonlet.{name}: {errors.needs_new_python()}")
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["cost", "dtypes", "errors", "layers", "model", "ops", "placement", "running", "topology", "view", "weights"]
