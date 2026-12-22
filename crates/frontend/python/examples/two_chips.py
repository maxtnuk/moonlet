"""The model of mlp.py for two chips, each with half of ffn."""

from mlp import mlp

from moonlet.model import build

TOPOLOGY = """\
level chip device
level node = chip × 2  nvswitch bw=900
"""

PLACEMENT = """\
place mlp on G:
  chip: ffn
"""

if __name__ == "__main__":
    model = build(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
    print(model.compile(TOPOLOGY, PLACEMENT).text, end="")
