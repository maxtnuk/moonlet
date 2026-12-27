"""Writes the text of a model, a topology, a placement, a plan or a hardware to a file, and keeps what somebody changed there."""

from __future__ import annotations

import os
from pathlib import Path

from .errors import Problem


def save(text: str, path: str | os.PathLike[str], overwrite: bool, what: str, read: str = "") -> None:
    """`what` is for example `plan`, and `read` the Python that reads its file, with `{}` for the path: `Plan.of({})`. Empty if there is none."""
    path, new = Path(path), text.encode()
    # a pipe or a device such as /dev/stdout has nothing to lose, and reading it could wait forever
    if not overwrite and path.is_file():
        there = path.read_bytes()
        if there == new:
            return
        # git can change the line ends. And a file is empty for a moment when several processes save the same text
        if there and _lines(there) != _lines(new):
            raise FileExistsError(str(_other_content(path, what, read)))
    # as bytes, so that Windows does not change the line ends
    path.write_bytes(new)


def _lines(text: bytes) -> bytes:
    return text.replace(b"\r\n", b"\n")


def _other_content(path: Path, what: str, read: str) -> Problem:
    message = f"`{path}` is there already, and is not this {what}. Somebody may have changed it by hand"
    first = f"read it with `{read.format(f'Path({str(path)!r})')}`, " if read else ""
    return Problem(message, help=(f"{first}save this {what} under another name, or replace the file with `overwrite=True`",))
