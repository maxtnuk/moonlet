"""The MLP of a Llama layer as a model, with the numbers of the PyTorch module."""

from pathlib import Path

import numpy as np

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology


# nn.Linear keeps its weight as {out, in}, so gate is {ffn, hidden}
def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)


model = build(mlp, {"tok": 6, "hidden": 4, "ffn": 16})
chips = Topology("chip", node=Level(2, "nvswitch"))
placement = Placement(model, chips, {"chip": "ffn"})

if __name__ == "__main__":
    # examples/llama-mlp/mlp.py wrote these with PyTorch
    saved = Path("examples/llama-mlp")
    names = ("x", "gate", "up", "down")
    x, gate, up, down = (np.load(saved / f"inputs/{n}.npy") for n in names)
    expected = np.load(saved / "expected.npy")

    with compile(placement).start(down=down) as devices:
        y = np.asarray(devices.run(x=x, gate=gate, up=up))
        print("the same as the module:", np.allclose(y, expected, atol=1e-6))

        # a mistake that no shape shows: gate and up exchanged
        y = np.asarray(devices.run(x=x, gate=up, up=gate))
        print("with gate and up exchanged:", np.allclose(y, expected, atol=1e-6))
