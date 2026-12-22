"""Prints what a bad example says. `python tests/show_bad.py write` writes it to the .txt files, to be read before a commit."""

import importlib.util
import os
import sys
from pathlib import Path

from moonlet import ModelError, build

BAD = Path(__file__).parent / "bad"


def said(name: str) -> str:
    spec = importlib.util.spec_from_file_location("bad_" + name, BAD / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    function, sizes, *settings = module.MODEL
    before = os.getcwd()
    os.chdir(BAD)
    try:
        build(function, sizes, **(settings[0] if settings else {})).check()
    except ModelError as e:
        return str(e).strip() + "\n"
    finally:
        os.chdir(before)
    return "no mistake was found\n"


if __name__ == "__main__":
    for path in sorted(BAD.glob("*.py")):
        text = said(path.stem)
        print(f"=== {path.stem}\n{text}")
        if sys.argv[1:] == ["write"]:
            path.with_suffix(".txt").write_text(text)
