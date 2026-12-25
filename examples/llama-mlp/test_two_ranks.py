"""The check for every change of distributed.py: pytest test_two_ranks.py"""

import subprocess
from pathlib import Path

from plan import placement

from moonlet.placement import compile

HERE = Path(__file__).parent


def test_two_ranks(tmp_path):
    subprocess.run(["torchrun", "--nproc-per-node", "2", "distributed.py", tmp_path], cwd=HERE, check=True)
    assert compile(placement).follow(tmp_path, inputs=HERE / "inputs")
