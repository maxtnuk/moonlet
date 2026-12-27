"""Whether the file of two_branches.py still computes the same after somebody changed it, and what is different."""

from pathlib import Path

from two_branches import model, placement

from moonlet.model import Plan
from moonlet.view import show

if __name__ == "__main__":
    changed = Plan.of(Path("both.system.moonlet"))
    print(changed.same(model))
    print(changed)
    show({"compiled": placement.compile(), "changed": changed}, "by-hand.html")
