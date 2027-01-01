"""Each file here is about one subject, with models that are right and models that are not.

For the second kind, comments under the lines have what is said, and the test compares them. `pytest --write` writes them again.
"""

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import with_comments

ROOT = Path(__file__).parents[4]

# these also run before Python 3.14. All others have models, which need it
OLD_PYTHON = ("test_dry_run.py", "test_recorded_names.py", "test_old_python.py", "test_shards.py", "test_torch.py", "test_torch_ops.py")
if sys.version_info < (3, 14):
    collect_ignore = [p.name for p in Path(__file__).parent.glob("test_*.py") if p.name not in OLD_PYTHON]


def pytest_addoption(parser):
    parser.addoption("--write", action="store_true", help="write the comments under the mistakes again; read them before a commit")


def pytest_sessionfinish(session):
    """In CI everything is installed, so a test that is left out is a mistake, such as a missing PyTorch."""
    skipped = session.config.pluginmanager.get_plugin("terminalreporter").stats.get("skipped", [])
    if "CI" in os.environ and skipped and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    if "CI" in os.environ:
        for report in terminalreporter.stats.get("skipped", []):
            terminalreporter.write_line(f"left out, which is an error in CI: {report.nodeid}: {report.longrepr[2]}", red=True)


@pytest.fixture
def mistakes(request):
    """Compares what is said about models with the comments under their lines, in the file of the test."""

    def compare(models: dict) -> None:
        text = request.path.read_text(encoding="utf-8")
        new = with_comments(text, str(request.path), models)
        if request.config.getoption("--write"):
            request.path.write_text(new, encoding="utf-8")
        else:
            assert new == text

    return compare


@pytest.fixture
def written(tmp_path, monkeypatch):
    """Writes a file and imports it. For files that change, and for those that should not be here."""
    monkeypatch.syspath_prepend(tmp_path)
    names = []

    def write(name: str, text: str):
        path = tmp_path / f"{name}.py"
        path.write_text(text, encoding="utf-8")
        names.append(name)
        # a file that is written right after another import is not found if the clock of the disk is coarse
        importlib.invalidate_caches()
        return path, importlib.import_module(name)  # noqa: TID251

    yield write
    for name in names:
        del sys.modules[name]


@pytest.fixture(scope="session")
def moonlet() -> Path:
    """The command `moonlet`, built from this folder."""
    if not shutil.which("cargo"):
        pytest.skip("cargo is not installed")
    build = ["cargo", "build", "--locked", "-p", "moonlet-tools", "--bin", "moonlet", "--message-format", "json"]
    said = subprocess.run(build, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
    (file,) = [file for line in said.splitlines() if (file := json.loads(line).get("executable"))]
    return Path(file)
