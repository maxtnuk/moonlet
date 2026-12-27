"""Estimated times: those of `moonlet-cost`, and what is said if there is none."""

import pickle
import re
import traceback
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import SIZES
from models import mlp

from moonlet.cost import Hardware, estimate
from moonlet.model import Model, Plan, UpTo
from moonlet.ops import cut, dot, join, softmax
from moonlet.placement import Placement
from moonlet.topology import Topology

COST = Path(__file__).parents[3] / "compiler" / "cost"
MODEL = Model(mlp, {a: SIZES[a] for a in ("tok", "hidden", "ffn")})
P = Placement(MODEL, Topology("chip").group("node", 2, "nvswitch", bw=900))
ALL = Hardware(1e14, 2e12, latency={"nvswitch": 1e-6}, bytes_per_s={"load": 1e11, "silu": 5e11})


@pytest.mark.parametrize("name, column", [("ffn-node-chip", 1), ("ffn-chip-node", 2)])
def test_the_times_of_the_command(name, column):
    """The page about the command shows its table, and a test there runs it."""
    page = (COST.parents[2] / "docs" / "cost.md").read_text(encoding="utf-8")
    total = [c.strip() for c in re.findall(r"^\| total .*", page, re.MULTILINE)[0].split("|")][4 + column]
    plan = Plan((COST / "tests" / "ir" / f"{name}.system.moonlet").read_text(encoding="utf-8"))
    e = estimate(plan, COST / "example.constants")
    assert re.fullmatch(r"(\S+) \(\+ 2 without a time\)", total)[1] == f"{e.known:.3e}".replace("e-0", "e-")
    assert str(e) == f"{e.known:.3e} s (+ 2 without a time)"
    assert [(i.kind, i.seconds) for i in e.unknown] == [("load", None)] * 2


def test_the_fastest():
    best = min((P | {"chip": axis} for axis in ("ffn", "hidden", "tok")), key=lambda q: estimate(q.compile(), ALL).seconds)
    times = {axis: estimate((P | {"chip": axis}).compile(), ALL).seconds for axis in ("ffn", "hidden", "tok")}
    assert best == P | {"chip": min(times, key=times.__getitem__)} and len(set(times.values())) == 3
    e = estimate(best.compile(), ALL)
    assert e.seconds == pytest.approx(e.known) and not e.unknown


def test_an_instruction_without_a_time_is_no_fast_one():
    """The plan that communicates has no time, and must not be found to be the fastest."""
    known = Hardware(1e14, 2e12, bytes_per_s={"load": 1e11})
    assert estimate(P.compile(), known).seconds > 0
    e = estimate((P | {"chip": "ffn"}).compile(), known)
    assert [(i.at, i.kind) for i in e.unknown] == [("nvswitch:ar1", "all_reduce")] and 0 < e.known
    with pytest.raises(
        ValueError,
        match=rf"^1 of {len(e.instructions)} instructions have no time.*`all_reduce`: the constants have no `latency\.nvswitch`$",
    ):
        min(({}, {"chip": "ffn"}), key=lambda lines: estimate((P | lines).compile(), known).seconds)
    no_bandwidth = P.on(Topology("chip").group("node", 2, "nvswitch")) | {"chip": "ffn"}
    with pytest.raises(ValueError, match="bandwidth of `nvswitch` is unknown"):
        _ = estimate(no_bandwidth.compile(), ALL).seconds


def two_batches[all, tok, hidden, ffn, a, b](x: {all, hidden}, w1: {hidden, ffn}, d1: {ffn, hidden}, w2: {hidden, ffn}, d2: {ffn, hidden}):
    p, q = cut(x, all, to=(a, b), sizes=(4096, 4096))
    p1 = dot(dot(p, w1, over=hidden), d1, over=ffn)
    p2 = dot(dot(p1, w2, over=hidden), d2, over=ffn)
    q1 = dot(dot(q, w1, over=hidden), d1, over=ffn)
    q2 = dot(dot(q1, w2, over=hidden), d2, over=ffn)
    return join((p2, q2), (a, b), to=all)


def test_what_is_hidden():
    """Half of the batch is computed while a sum of the other half is on its way."""
    model = Model(two_batches, {"all": 8192, "hidden": 4096, "ffn": 16384})
    p = Placement(model, Topology("chip").group("node", 8, "nvswitch", bw=900), {"chip": "ffn"})
    e = estimate(p.compile(), ALL, loaded=True)
    sums = [i for i in e.instructions if i.kind == "all_reduce"]
    assert len(sums) == 4 and {i.seconds for i in e.instructions if i.kind == "load"} == {0.0}
    # the sum before the second half is hidden, and the three others are not
    assert e.hidden == pytest.approx(1 / 4)
    assert e.seconds - e.overlapped == pytest.approx(sums[0].seconds)
    assert [x.at for x in e.exposed] == [sums[0].at, sums[2].at, sums[3].at]
    assert "waits for it" in e.exposed[0].why and "could be computed meanwhile" in e.exposed[0].why
    assert str(e) == f"{e.seconds:.3e} s, overlapped {e.overlapped:.3e} s, 25% of the communication hidden"
    # the same numbers, from when every line runs
    one, together = e.spans(overlap=False), e.spans(overlap=True)
    assert max(s.end for s in one) == e.seconds and max(s.end for s in together) == e.overlapped
    assert [s.at for s in together] == [i.at for i in e.instructions] and {s.devices for s in together} == {tuple(range(8))}
    assert all(s.end - s.start == pytest.approx(i.seconds) for s, i in zip(together, e.instructions, strict=True))
    # the hidden sum is on its way only while the devices compute
    sent = next(s for s in together if s.at == sums[1].at)
    computing = [s for s in together if s.at.startswith("chip:") and s.start < sent.end and s.end > sent.start]
    assert sum(min(s.end, sent.end) - max(s.start, sent.start) for s in computing) == pytest.approx(sent.end - sent.start)
    alone = estimate(Placement(MODEL, P.topology).compile(), ALL)
    assert alone.hidden is None and alone.exposed == () and alone.overlapped == alone.seconds
    assert str(alone) == f"{alone.seconds:.3e} s, overlapped {alone.seconds:.3e} s"


def test_the_rounds_of_a_loop():
    """The first product of a round is computed while the sum of the round before it is on its way."""
    head = P.compile().text.split("program\n")[0]
    lines = """  chip:ld1: load x ← ext → x : {t:4, h:4/chip} f64
  chip:lp1: loop i:2 ahead=1 → y : {t:4, h:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[t/i, h/chip] → p : {t:4/i, h:4/chip} f64
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1] → y.i : {t:4/i, h:4} f64 ^  after(chip:e1)
    yield y.i
  return y
"""
    e = estimate(Plan(f"{head}program\n{lines}"), ALL, loaded=True)
    assert [(i.at, i.rounds) for i in e.instructions] == [
        ("chip:ld1", ()),
        ("chip:e1", (0,)),
        ("nvswitch:ag1", (0,)),
        ("chip:e1", (1,)),
        ("nvswitch:ag1", (1,)),
    ]
    spans = {(s.at, s.rounds): s for s in e.spans(overlap=True)}
    assert spans["chip:e1", (1,)].start == spans["nvswitch:ag1", (0,)].start == spans["chip:e1", (0,)].end
    assert [(x.at, x.rounds) for x in e.exposed][-1] == ("nvswitch:ag1", (1,))


def test_without_a_time_nothing_is_said_about_overlap():
    e = estimate((P | {"chip": "ffn"}).compile(), Hardware(1e14, 2e12), loaded=True)
    for name in ("seconds", "overlapped", "hidden", "exposed"):
        with pytest.raises(ValueError, match="1 of .* have no time"):
            getattr(e, name)
    with pytest.raises(ValueError, match="1 of .* have no time"):
        e.spans(overlap=True)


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
    with pytest.raises(ValueError, match=re.escape(f"{file}: the constants must give `memory_bytes_per_s`, greater than 0")):
        Hardware.of(file)


def test_a_file_with_other_speeds_stays(tmp_path):
    file, other = tmp_path / "a.constants", replace(ALL, start=1e-6)
    ALL.save(file)
    before = file.read_bytes()
    ALL.save(file)
    with pytest.raises(FileExistsError) as e:
        other.save(file)
    assert "is not this hardware" in str(e.value)
    assert traceback.extract_tb(e.value.__traceback__)[-1].filename == __file__
    assert eval(str(e.value).split("read it with `")[1].split("`")[0]) == ALL
    assert file.read_bytes() == before
    other.save(file, overwrite=True)
    assert Hardware.of(file) == other


@pytest.mark.parametrize(
    "make, says",
    [
        (lambda: Hardware(0, 1), "the constants must give `muls_per_s`, greater than 0"),
        (lambda: Hardware(1, 1, latency={"ib": -1}), "`latency.ib` has to be a number of seconds"),
        (lambda: Hardware(1, 1, bytes_per_s={"softmx": 1}), "no instruction has this name"),
        (lambda: Hardware(1, 1, step={"softmax": -1}), "`step.softmax` has to be a number of seconds, 0 or more"),
        (lambda: Hardware(1, 1, memories={"sram": 0}), "the constants must give more than 0 for `memory_bytes_per_s.sram`"),
        (lambda: Hardware(1, 1, start=-1), "`start` has to be a number of seconds, 0 or more"),
    ],
)
def test_wrong_hardware(make, says):
    with pytest.raises(ValueError, match=says):
        make()


def test_several_memories(tmp_path):
    """A copy takes its bytes by the 32 GB/s of the topology, and the product those that it reads and writes by the speed of `scratch`."""
    plan = Plan((COST.parents[2] / "examples" / "matmul-4-cores.system.moonlet").read_text(encoding="utf-8"))
    one = Hardware(1e14, 2e12, latency={"noc": 1e-6})
    with pytest.raises(ValueError, match=re.escape("the constants have no `memory_bytes_per_s.scratch`")):
        print(estimate(plan, one, loaded=True).seconds)
    two = replace(one, memories={"scratch": 1e12})
    two.save(tmp_path / "a.constants")
    assert "memory_bytes_per_s.scratch 1e+12" in (tmp_path / "a.constants").read_text(encoding="utf-8")
    assert Hardware.of(tmp_path / "a.constants") == two and hash(two) == hash(Hardware.of(tmp_path / "a.constants"))
    times = {i.at: i.seconds for i in estimate(plan, two, loaded=True).instructions}
    assert times["core:cp1"] == pytest.approx(32768 / 32e9) and times["core:cp2"] == pytest.approx(262144 / 32e9)
    assert times["core:m1"] == pytest.approx((32768 + 262144 + 131072) / 1e12)
    plan.show(tmp_path / "a.html", hardware=two)
    assert '"id":"estimate"' in (tmp_path / "a.html").read_text(encoding="utf-8")


def softmax_over_tok[tok, hidden](x: {tok, hidden}) -> {tok, hidden}:
    return softmax(x, over=tok)


def softmax_over_hidden[tok, hidden](x: {tok, hidden}) -> {tok, hidden}:
    return softmax(x, over=hidden)


@pytest.mark.parametrize("model, cells", [(softmax_over_tok, 6), (softmax_over_hidden, 0)])
def test_a_step_for_each_cell_along_another_axis_than_the_last(model, cells, tmp_path):
    plan = Placement(Model(model, {"tok": 6, "hidden": 4}), Topology("chip").group("node", 1, "pcie", bw=1), {}).compile()
    slow = replace(ALL, step={"softmax": 1.0})
    slow.save(tmp_path / "a.constants")
    assert Hardware.of(tmp_path / "a.constants") == slow
    assert estimate(plan, slow).known - estimate(plan, ALL).known == pytest.approx(cells)


def test_every_compute_line_starts_once(tmp_path):
    """In a loop in every round, but no `load` and no communication."""
    slow = replace(ALL, start=1.0)
    (tmp_path / "a.constants").write_text("muls_per_s 1\nmemory_bytes_per_s 1\nstart 1\n", encoding="utf-8")
    assert Hardware.of(tmp_path / "a.constants") == Hardware(1, 1, start=1)
    plan = (P | {"chip": "ffn", "time": "tok:2"}).compile()
    with_it, without = estimate(plan, slow).instructions, estimate(plan, ALL).instructions
    more = {(i.at, i.rounds): round(i.seconds - j.seconds, 6) for i, j in zip(with_it, without, strict=True)}
    assert {i.kind for i in without if more[i.at, i.rounds] == 0} == {"load", "all_reduce"}
    assert {i.kind for i in without if more[i.at, i.rounds] == 1} >= {"matmul", "silu", "cut"} and set(more.values()) == {0, 1}


def test_what_cannot_be_estimated():
    with pytest.raises(TypeError, match="`estimate` needs a plan"):
        estimate(P, ALL)
    with pytest.raises(ValueError, match="plan:1"):
        estimate(Plan("no plan\n"), ALL)


def test_an_open_size_counts_with_the_most_that_it_can_be():
    def of(tok) -> float:
        return estimate(Placement(Model(mlp, {"tok": tok, "hidden": 4, "ffn": 16}), P.topology).compile(), ALL).seconds

    assert of(UpTo(16)) == of(16) > of(8)
