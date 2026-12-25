import numpy as np

from moonlet.model import build
from moonlet.ops import dot, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {ffn, hidden}, down: {hidden, ffn}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


model = build(mlp, {"tok": 4, "hidden": 6, "ffn": 8})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "ffn"}))

# record.py wrote the logs, with PyTorch on two ranks
weights = {"x": np.load("inputs/x.npy"), "down": np.load("inputs/down_proj.npy"), "up": np.load("inputs/up_proj.npy")}
answer = plan.follow("logs", inputs=weights)
print(answer)
