"""Pages for a browser: several plans next to each other, or a run of a PyTorch program. A single plan has `Plan.show`."""

from __future__ import annotations

import os
from collections.abc import Mapping

from . import _native
from ._hardware import Hardware
from ._plan import Plan, draw, page_file

__all__ = ["show"]


def show(
    what: Mapping[str, Plan] | str | os.PathLike[str],
    path: str | os.PathLike[str],
    /,
    *,
    hardware: Hardware | os.PathLike[str] | None = None,
) -> None:
    """Writes one page for several plans of the same model, each with a name of yours:

        show({"ffn": a, "hidden": b}, "both.html")

    `hardware` gives them times, as in `Plan.show`. They must read the same inputs and return the same.

    With a folder instead, it is a page of the run that `moonlet.torch.Recorder` recorded there: `show("run", "run.html")`. That needs no plan.

    What cannot be drawn raises `ValueError`."""
    if isinstance(what, Mapping):
        if not what or not all(isinstance(name, str) and isinstance(plan, Plan) for name, plan in what.items()):
            raise TypeError('`show` needs names and plans, as in `{"ffn": a, "hidden": b}`')
        draw(what, path, hardware)
        return
    if isinstance(what, Plan):
        raise TypeError('`show` is for several plans, as in `{"ffn": a, "hidden": b}`. For a single one, write `plan.show(path)`')
    if not isinstance(what, (str, os.PathLike)):
        raise TypeError(
            f'`show` needs a dictionary of plans, as in `{{"ffn": a, "hidden": b}}`, or the folder of a run, not a `{type(what).__name__}`'
        )
    if hardware is not None:
        raise TypeError("`hardware=` is for plans. The times of a run are from `torch.profiler`")
    to = page_file(path)
    to.write_text(_native.run_page(os.fspath(what)), encoding="utf-8", newline="\n")
