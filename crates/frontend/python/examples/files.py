"""The four files behind small_mlp.py."""

from pathlib import Path

from small_mlp import chips, model, placement

if __name__ == "__main__":
    folder = Path("mlp")
    folder.mkdir(exist_ok=True)
    model.save(folder / "mlp.logical.moonlet")
    chips.save(folder / "two-chips.topo.moonlet")
    placement.save(folder / "split-ffn.place.moonlet")
    placement.compile().save(folder / "plan.system.moonlet")
