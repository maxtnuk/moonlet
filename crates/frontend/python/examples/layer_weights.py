"""The weights of all layers in one array, given to a model that repeats a layer."""

import numpy as np
from layers import model
from small_mlp import chips

from moonlet.placement import Placement, compile


def of_layers(name, stacked):
    """An input for each layer: the axis of the layers is the first one of the array."""
    return {f"{name}@{layer}": weight for layer, weight in enumerate(stacked)}


if __name__ == "__main__":
    random = np.random.default_rng(0)
    x = random.normal(size=(8, 4)).astype("float32")
    first = {
        "p.first.up": random.normal(size=(4, 16), scale=0.1).astype("float32"),
        "p.first.down": random.normal(size=(16, 4), scale=0.1).astype("float32"),
    }
    up = random.normal(size=(3, 4, 16), scale=0.1).astype("float32")
    down = random.normal(size=(3, 16, 4), scale=0.1).astype("float32")

    plan = compile(Placement(model, chips, {"chip": "ffn"}))
    with plan.start(first | of_layers("p.layers.up", up) | of_layers("p.layers.down", down)) as devices:
        y = np.asarray(devices.run(x=x))

    # the same without dividing anything
    for u, d in zip([first["p.first.up"], *up], [first["p.first.down"], *down], strict=True):
        h = x @ u
        x = x + h / (1 + np.exp(-h)) @ d
    print(np.allclose(y, x, rtol=1e-4))
