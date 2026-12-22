"""Prints what is said about the models in `bad.py`: `python tests/show_bad.py called`. With `write` instead of a name, all
of it goes to `bad.txt`. Read that before a commit."""

import os
import sys
from pathlib import Path

import bad

from moonlet import ModelError, build

HERE = Path(__file__).parent
SIZES = {"tok": 8, "hidden": 4, "ffn": 16, "layer": 3}

# the models, with the settings of those that have some, and the sizes if they are not SIZES
MODELS = {
    "called": {},
    "local_name": {},
    "names": {},
    "products": {},
    "grammar": {"big": False},
    "reserved": {},
    "missing_size": {"sizes": {"tok": 8, "hidden": 4}},
    "sizes": {"sizes": {"token": 8, "hidden": 0}, "depp": True},
    "same_axis": {},
    "checked_result": {},
    "tensor_condition": {},
    "tensor_loop": {},
    "outside": {},
    "recursion": {"n": 3},
    "layers": {},
    "layers_body": {},
    "checked_layers": {},
    "optional": {},
    "optional_differs": {},
}


def said(name: str) -> str:
    function = getattr(bad, name)
    settings = dict(MODELS[name])
    sizes = settings.pop("sizes", None) or {str(a): SIZES[str(a)] for a in function.__type_params__}
    before = Path.cwd()
    os.chdir(HERE)
    try:
        build(function, sizes, **settings).check()
    except ModelError as e:
        return str(e).strip() + "\n"
    finally:
        os.chdir(before)
    return "no mistake was found\n"


def expected() -> dict[str, str]:
    parts = (HERE / "bad.txt").read_text(encoding="utf-8").split("=== ")[1:]
    return dict(p.rstrip("\n").split("\n", 1) for p in parts)


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        text = "\n".join(f"=== {name}\n{said(name)}" for name in MODELS)
        (HERE / "bad.txt").write_text(text, encoding="utf-8")
    else:
        for name in sys.argv[1:]:
            print(said(name), end="")
