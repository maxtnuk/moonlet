"""The model of small_mlp.py on two chips and on one: both have to give the same."""

import numpy as np
from small_mlp import model, placement

from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

one_chip = Topology("chip", node=Level(1, "nvswitch"))
random = np.random.default_rng(1)
inputs = {
    "x": random.normal(size=(8, 4)).astype("float32"),
    "up": random.normal(size=(4, 16)).astype("float32"),
    "down": random.normal(size=(16, 4)).astype("float32"),
}


def result(placement):
    with compile(placement).start() as devices:
        return np.asarray(devices.run(inputs))


if __name__ == "__main__":
    print(np.allclose(result(placement), result(Placement(model, one_chip)), atol=1e-5))
