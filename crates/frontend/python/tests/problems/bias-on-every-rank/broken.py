from moonlet.model import build
from moonlet.ops import dot
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def layer[tok, hidden, out](x: {tok, hidden}, w: {hidden, out}, bias: {out}) -> {tok, out}:
    return dot(x, w, over=hidden) + bias


model = build(layer, {"tok": 5, "hidden": 6, "out": 4})
chips = Topology("chip").group("node", 2, "nvswitch")
plan = compile(Placement(model, chips, {"chip": "hidden"}))

# record.py wrote the logs, with PyTorch on two ranks
answer = plan.follow("logs/broken", inputs="inputs")
print(answer)
