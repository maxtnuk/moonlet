from moonlet.model import Model
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {ffn, hidden}, down: {hidden, ffn}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


model = Model(mlp, {"tok": 4, "hidden": 6, "ffn": 8})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = Placement(model, chips, {"chip": "ffn"}).compile()

# ../files-of-the-inputs/record.py wrote the recording, with PyTorch on two ranks. It says nothing of the numbers of the inputs
print(plan.follow("run/right"))
