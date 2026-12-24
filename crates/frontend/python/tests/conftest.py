import importlib
import os
import sys

import pytest
from helpers import with_comments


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
        return path, importlib.import_module(name)  # noqa: TID251

    yield write
    for name in names:
        del sys.modules[name]
