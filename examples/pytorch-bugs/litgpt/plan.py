"""What the MLP of Pythia should compute, and how it is divided: python plan.py run/wrong"""

import sys

from moonlet.model import Model
from moonlet.ops import dot, op
from moonlet.placement import Placement
from moonlet.topology import Topology


@op
def act[*rest](x: {*rest}) -> {*rest}: ...


def mlp[b, tok, hidden, ffn](x: {b, tok, hidden}, up: {ffn, hidden}, up_bias: {ffn}, down: {hidden, ffn}, down_bias: {hidden}) -> {b, tok, hidden}:
    h = act(dot(x, up, over=hidden) + up_bias)
    return dot(h, down, over=ffn) + down_bias


model = Model(mlp, {"b": 1, "tok": 5, "hidden": 6, "ffn": 12})
chips = Topology("chip").group("node", 2, "nvlink")
plan = Placement(model, chips, {"chip": "ffn"}).compile()

if __name__ == "__main__":
    plan.show("litgpt.html")
    answer = plan.follow(sys.argv[1], inputs="inputs")
    print(answer)
    sys.exit(not answer)
