"""`save` of a model, a topology, a placement and a plan: what is in the file already stays, if it is something else."""

import os
import subprocess
import traceback
from pathlib import Path

import pytest

from moonlet.model import Model, Plan
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](x: {tok, hidden}, up: {hidden, ffn}, down: {ffn, hidden}) -> {tok, hidden}:
    return dot(silu(dot(x, up, over=hidden)), down, over=ffn)


model = Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16})
topology = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, topology, {"chip": "ffn"})
plan = placement.compile()
ALL = {"model": model, "topology": topology, "placement": placement, "plan": plan}
each = pytest.mark.parametrize("what", ALL)


@each
@pytest.mark.parametrize(
    "change",
    [lambda text: f"# looked at\n{text}", lambda text: text.removesuffix("\n"), lambda _: "notes\n", lambda _: "\N{EURO SIGN}"],
    ids=["by hand", "cut", "no moonlet", "no newline"],
)
def test_a_file_with_something_else_stays(what, change, tmp_path):
    file, made = tmp_path / "a.moonlet", ALL[what]
    before = change(made.text).encode()
    file.write_bytes(before)
    with pytest.raises(FileExistsError) as e:
        made.save(file)
    message, help = str(e.value).split("\n  help: ")
    assert message.startswith(f"`{file}` is there already, and is not this {what}.")
    assert f"save this {what} under another name" in help
    assert traceback.extract_tb(e.value.__traceback__)[-1].filename == __file__
    assert file.read_bytes() == before
    made.save(str(file), overwrite=True)
    assert file.read_bytes() == made.text.encode()


@pytest.mark.parametrize("what", ["topology", "placement", "plan"])
def test_the_help_reads_the_file(what, tmp_path):
    # with braces, which are not a place for something else
    file, made = tmp_path / "{a}.moonlet", ALL[what]
    file.write_text("notes\n", encoding="utf-8")
    with pytest.raises(FileExistsError) as e:
        made.save(file)
    made.save(file, overwrite=True)
    code = str(e.value).split("read it with `")[1].split("`")[0]
    names = {"Path": Path, "Plan": Plan, "Placement": Placement, "Topology": Topology, "model": model, "topology": topology}
    assert eval(code, names).text == made.text


@each
@pytest.mark.parametrize("there", [b"", b"\r\n", None], ids=["empty", "other line ends", "nothing"])
def test_it_writes_where_nothing_is_lost(what, there, tmp_path):
    file, made = tmp_path / "a.moonlet", ALL[what]
    if there is not None:
        file.write_bytes(there and made.text.encode().replace(b"\n", there))
    made.save(file)
    assert file.read_bytes() == made.text.encode()


def test_a_text_with_the_line_ends_of_windows(tmp_path):
    file = tmp_path / "a.topo.moonlet"
    topology.save(file)
    windows = Topology.of(topology.text.replace("\n", "\r\n"))
    windows.save(file)
    assert file.read_bytes() == windows.text.encode() != topology.text.encode()


@each
def test_the_same_again_is_not_written(what, tmp_path):
    file, made = tmp_path / "a.moonlet", ALL[what]
    made.save(file)
    os.utime(file, ns=(0, 0))
    made.save(file)
    assert file.stat().st_mtime_ns == 0


def test_what_is_no_file(tmp_path):
    with pytest.raises(OSError, match="directory|denied"):
        plan.save(tmp_path)
    if hasattr(os, "mkfifo"):
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        with subprocess.Popen(["cat", pipe], stdout=subprocess.PIPE) as reader:
            plan.save(pipe)
            assert reader.communicate(timeout=30)[0] == plan.text.encode()
