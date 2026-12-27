"""Settings: `if`, `for` and arithmetic with them are done by `Model`."""

import dataclasses
import enum

import mixed
import parts
from helpers import body, text_of

from moonlet.model import Model
from moonlet.ops import silu


class Kind(enum.Enum):
    PLAIN = 1
    DEEP = 2


@dataclasses.dataclass
class Config:
    kind: Kind
    rounds: int = 1


def by_kind[tok, hidden](x: {tok, hidden}, cfg: Config, f=silu):
    if cfg.kind is Kind.DEEP and cfg.rounds > 0:
        for i, name in enumerate(["a", "b"] * cfg.rounds):
            x = f(x) if name == "a" else x + x
    elif cfg.kind in (Kind.PLAIN,):
        return x + f(x)
    return x


def test_only_the_result_is_in_the_text():
    assert body(text_of(by_kind, cfg=Config(Kind.PLAIN)), "by_kind") == ["return x + silu(x)"]
    assert body(text_of(by_kind, cfg=Config(Kind.DEEP, 2)), "by_kind") == ["x = silu(x)", "x = x + x"] * 2 + ["return x"]
    assert body(text_of(by_kind, cfg=Config(Kind.PLAIN), f=parts.kept), "by_kind") == ["return x + kept(x)"]


def test_one_setting_changes_the_layers():
    dense, moe = (text_of(mixed.net, mixed.SIZES, cfg=mixed.Config(moe=b)) for b in (False, True))
    assert "expert" not in dense
    assert "moe_layer" not in dense
    assert "params Moe:" in moe
    assert "x = repeat moe over moe_layer (x, p.back)" in moe


def test_settings_that_change_later():
    cfg, sizes = Config(Kind.DEEP, 1), {"tok": 8, "hidden": 4}
    m = Model(by_kind, sizes, cfg=cfg)
    before = m.text
    cfg.rounds = 5
    assert m.text == before
    assert Model(by_kind, sizes, cfg=cfg).text != before


# ---------------- tensors are not settings ----------------
# fmt: off


def tensor_condition[tok, hidden](x: {tok, hidden}):
    if x > 0:
#      ^ a condition has to be known when the text is written, but this is a tensor `{tok, hidden}`
#      help: it can depend on settings, but not on tensors or weights
        x = silu(x)
    return x


def tensor_loop[tok, hidden](x: {tok, hidden}):
    for i in x:
#            ^ a loop needs a `Stack` or something known now, but this is a tensor `{tok, hidden}`
#            help: the number of rounds cannot depend on a tensor
        x = silu(x)
    return x


def size_of_axis[tok, hidden](x: {tok, hidden}):
    return x * hidden**-0.5
#              ^^^^^^ `hidden` is an axis, not a value
#              help: axes go where an operation asks for one: `over=`, `axis=`, `to=`
#              help: for its size, add an input `hidden_size: int`, and call `Model(…, hidden_size=…)`


# fmt: on


def test_size_as_a_setting():
    """What the help of `size_of_axis` says."""

    def scaled[tok, hidden](x: {tok, hidden}, hidden_size: int):
        return x * hidden_size**-0.5

    assert body(text_of(scaled, hidden_size=4), "scaled") == ["return x * 0.5"]


def test_mistakes(mistakes):
    mistakes({tensor_condition: {}, tensor_loop: {}, size_of_axis: {}})
