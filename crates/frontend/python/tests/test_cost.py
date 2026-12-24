"""Estimated times: those of `moonlet-cost`, and what is said if there is none."""

import pickle
import re
from pathlib import Path

import pytest
from helpers import SIZES
from models import mlp

from moonlet.cost import Hardware, estimate
from moonlet.model import System, UpTo, build
from moonlet.placement import Placement, compile
from moonlet.topology import Level, Topology

COST = Path(__file__).parents[3] / "compiler" / "cost"
MODEL = build(mlp, {a: SIZES[a] for a in ("tok", "hidden", "ffn")})
P = Placement(MODEL, Topology("chip", node=Level(2, "nvswitch", bw=900)))
ALL = Hardware(1e14, 2e12, latency={"nvswitch": 1e-6}, bytes_per_s={"load": 1e11, "silu": 5e11})


@pytest.mark.parametrize("name, column", [("ffn-node-chip", 1), ("ffn-chip-node", 2)])
def test_the_times_of_the_command(name, column):
    """The page about the command shows its table, and a test there runs it."""
    page = (COST.parents[2] / "docs" / "cost.md").read_text(encoding="utf-8")
    total = [c.strip() for c in re.findall(r"^\| total .*", page, re.MULTILINE)[0].split("|")][4 + column]
    plan = System((COST / "tests" / "ir" / f"{name}.system.moonlet").read_text(encoding="utf-8"))
    e = estimate(plan, COST / "example.constants")
    assert re.fullmatch(r"(\S+) \(\+ 2 without a time\)", total)[1] == f"{e.known:.3e}".replace("e-0", "e-")
    assert str(e) == f"{e.known:.3e} s (+ 2 without a time)"
    assert [(i.kind, i.seconds) for i in e.unknown] == [("load", None)] * 2


def test_the_fastest():
    best = min((P | {"chip": axis} for axis in ("ffn", "hidden", "tok")), key=lambda q: estimate(compile(q), ALL).seconds)
    times = {axis: estimate(compile(P | {"chip": axis}), ALL).seconds for axis in ("ffn", "hidden", "tok")}
    assert best == P | {"chip": min(times, key=times.__getitem__)} and len(set(times.values())) == 3
    e = estimate(compile(best), ALL)
    assert e.seconds == e.known == pytest.approx(sum(i.seconds for i in e.instructions)) and not e.unknown
    assert str(e) == f"{e.seconds:.3e} s"


def test_an_instruction_without_a_time_is_no_fast_one():
    """The plan that communicates has no time, and must not be found to be the fastest."""
    known = Hardware(1e14, 2e12, bytes_per_s={"load": 1e11})
    assert estimate(compile(P), known).seconds > 0
    e = estimate(compile(P | {"chip": "ffn"}), known)
    assert [(i.at, i.kind) for i in e.unknown] == [("nvswitch:ar1", "all_reduce")] and 0 < e.known
    with pytest.raises(
        ValueError, match=rf"^1 of {len(e.instructions)} instructions have no time.*all_reduce: the constants have no latency\.nvswitch$"
    ):
        min(({}, {"chip": "ffn"}), key=lambda lines: estimate(compile(P | lines), known).seconds)
    no_bandwidth = P.on(Topology("chip", node=Level(2, "nvswitch"))) | {"chip": "ffn"}
    with pytest.raises(ValueError, match="bandwidth of nvswitch is unknown"):
        _ = estimate(compile(no_bandwidth), ALL).seconds


def test_the_hardware(tmp_path):
    file = tmp_path / "a.constants"
    file.write_text(
        "muls_per_s 1e14\nmemory_bytes_per_s 2e12\nlatency.nvswitch 1e-6\nbytes_per_s.load 1e11\nbytes_per_s.silu 5e11\n", encoding="utf-8"
    )
    assert Hardware.of(file) == ALL and hash(Hardware.of(file)) == hash(ALL) and pickle.loads(pickle.dumps(ALL)) == ALL
    latency = {"nvswitch": 1e-6}
    mine = Hardware(1e14, 2e12, latency=latency)
    latency["ib"] = 1.0
    assert mine.latency == {"nvswitch": 1e-6}
    file.write_text("muls_per_s 1e14\nspeed 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{file}: the constants must give memory_bytes_per_s, greater than 0")):
        Hardware.of(file)


@pytest.mark.parametrize(
    "make, says",
    [
        (lambda: Hardware(0, 1), "the constants must give muls_per_s, greater than 0"),
        (lambda: Hardware(1, 1, latency={"ib": -1}), "latency.ib has to be a number of seconds"),
        (lambda: Hardware(1, 1, bytes_per_s={"softmx": 1}), "no instruction has this name"),
    ],
)
def test_wrong_hardware(make, says):
    with pytest.raises(ValueError, match=says):
        make()


def test_what_cannot_be_estimated():
    with pytest.raises(TypeError, match="estimate needs a plan"):
        estimate(P, ALL)
    with pytest.raises(ValueError, match="plan:1"):
        estimate(System("no plan\n"), ALL)


def test_an_open_size_counts_with_the_most_that_it_can_be():
    def of(tok) -> float:
        return estimate(compile(Placement(build(mlp, {"tok": tok, "hidden": 4, "ffn": 16}), P.topology)), ALL).seconds

    assert of(UpTo(16)) == of(16) > of(8)
