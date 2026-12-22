"""The text of a model, and checking it with the `moonlet` program."""

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ._problem import ModelError, Place, Problem
from ._text import Page


@dataclass(frozen=True)
class Model:
    """A finished logical program."""

    name: str
    """The name of its first function."""
    text: str
    _page: Page = field(repr=False, compare=False)

    def source(self, line: int, column: int | None = None) -> Place | None:
        """The Python code that wrote a line of the text, or a place in it. Both numbers are from 1."""
        return self._page.place(line, column)

    def save(self, path: str | os.PathLike[str]) -> None:
        Path(path).write_text(self.text, encoding="utf-8")

    def check(self, program: str | os.PathLike[str] | None = None) -> tuple[Problem, ...]:
        """Checks the text with `moonlet logical`, and gives its warnings. Mistakes raise `ModelError`.

        `program` is the path of `moonlet`. Without it, it is the one in the variable `MOONLET`, or on the `PATH`.
        """
        return self._run(program)[1]

    def flat(self, program: str | os.PathLike[str] | None = None) -> str:
        """The program with one computation in each line."""
        return self._run(program)[0]

    def _run(self, program: str | os.PathLike[str] | None) -> tuple[str, tuple[Problem, ...]]:
        found = shutil.which(program or os.environ.get("MOONLET") or "moonlet")
        if found is None:
            raise FileNotFoundError("the program moonlet was not found, so nothing was checked. Build it with cargo, and put it on the PATH or in the variable MOONLET")
        with tempfile.TemporaryDirectory() as folder:
            self.save(Path(folder, "model"))
            r = subprocess.run([os.path.abspath(found), "logical", "model"], cwd=folder, capture_output=True, encoding="utf-8")
        problems = self._problems(r.stderr) if r.returncode == 0 else self._problems(r.stderr + r.stdout)
        errors = [p for p in problems if not p.warning]
        if errors:
            raise ModelError(errors)
        if r.returncode != 0:
            raise RuntimeError(f"{found} ended with {r.returncode}: {(r.stderr or r.stdout).strip()}")
        return r.stdout, tuple(problems)

    def _problems(self, shown: str) -> list[Problem]:
        """What the program printed, with places in the Python code."""
        out: list[Problem] = []
        for line in shown.splitlines():
            if m := re.match(r"model(?::(\d+):(\d+))?: (warning: )?(.*)", line):
                at = self.source(int(m[1]), int(m[2])) if m[1] else None
                out.append(Problem(m[4], at, warning=bool(m[3])))
            elif not out:
                continue
            elif m := re.match(r"  help: (.*)", line):
                help = re.sub(r"\*\[(.*?)\]", r"dot(…, …, over=\1)", m[1])
                out[-1] = Problem(out[-1].message, out[-1].place, (*out[-1].help, help), out[-1].calls, out[-1].warning)
            elif m := re.match(r"  in (\w+)(?:, called in line (\d+))?", line):
                call = (m[1], self.source(int(m[2])) if m[2] else None)
                out[-1] = Problem(out[-1].message, out[-1].place, out[-1].help, (*out[-1].calls, call), out[-1].warning)
        return out
