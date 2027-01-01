"""`moonlet.torch.dry_run` with the bugs of `examples/pytorch-bugs`, which it finds as their recordings on devices do."""

import runpy
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
    import torch.distributed as dist

    from moonlet.torch import Recorder, dry_run
except ModuleNotFoundError:
    torch = None

pytestmark = pytest.mark.skipif(torch is None, reason="PyTorch is not installed")

BUGS = Path(__file__).parents[4] / "examples/pytorch-bugs"
MATCHES = "matches, if the inputs have the cells that the plan says"


@pytest.mark.parametrize(
    ("bug", "version", "answer"),
    [
        ("bias", "wrong", "layer.py:7: `add` of `dot.p` and `b`, before the ranks added up their parts"),
        ("bias", "forgotten", "layer.py:19: `dot.p` is used at layer.py:20 before the ranks added up their parts"),
        ("bias", "fixed", MATCHES),
        ("group", "wrong", "layer.py:10: `all_reduce` of `product.p` over ranks that have the same part of the sum"),
        ("group", "fixed", MATCHES),
        ("mean", "wrong", "layer.py:7: `sum.p` is multiplied by 0.3333333333333333, and by 0.16666666666666666 in the plan"),
        ("mean", "fixed", MATCHES),
        ("order", "wrong", "is `layer` with its cells in another order"),
        ("order", "fixed", MATCHES),
    ],
)
def test_it_finds_the_bugs_of_the_examples(bug: str, version: str, answer: str, tmp_path: Path) -> None:
    layer = runpy.run_path(str(BUGS / bug / "layer.py"))
    plan = runpy.run_path(str(BUGS / bug / "plan.py"))["plan"]
    whole = {file.stem: torch.from_numpy(np.load(file)) for file in sorted((BUGS / bug / "inputs").glob("*.npy"))}

    def main() -> None:
        dist.init_process_group("gloo")
        mine = layer["piece"](dist.get_rank(), **whole)
        with Recorder(tmp_path) as rec:
            rec.call(layer[version], **mine)
        dist.destroy_process_group()

    dry_run(main, ranks=4 if bug == "group" else 2)
    found = plan.follow(tmp_path)
    assert answer in str(found)
    assert found.kind == ("different" if answer != MATCHES else "matches if")
