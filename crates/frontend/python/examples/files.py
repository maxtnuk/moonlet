"""The four files behind small_mlp.py."""

from pathlib import Path

from small_mlp import chips, model, placement

from moonlet.placement import compile

if __name__ == "__main__":
    folder = Path("mlp")
    folder.mkdir()
    model.save(folder / "mlp.logical.moonlet")
    chips.save(folder / "two-chips.topo.moonlet")
    placement.save(folder / "split-ffn.place.moonlet")
    compile(placement).save(folder / "plan.system.moonlet")
