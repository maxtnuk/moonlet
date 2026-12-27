"""An axis that every device computes in pieces, one after the other."""

import pytest

from moonlet.errors import ModelError
from moonlet.model import Model
from moonlet.ops import dot, flatten, silu
from moonlet.placement import Placement

CHIPS = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n"


def mlp[tok, hidden, ffn](x: {tok, hidden}, u: {hidden, ffn}, d: {ffn, hidden}) -> {tok, hidden}:
    return dot(silu(dot(x, u, over=hidden)), d, over=ffn)


def flat[tok, hidden, all](x: {tok, hidden}, w: {all}) -> {all}:
    return flatten(silu(x), (tok, hidden), to=all) * w


PLACED = Placement(Model(mlp, {"tok": 8, "hidden": 4, "ffn": 16}), CHIPS, {"chip": "ffn"})


@pytest.mark.parametrize("pieces", ["tok:2", "ffn:2"])
def test_a_line_for_pieces(pieces):
    plan = (PLACED | {"time": pieces}).compile()
    assert "_i1: matmul" in plan.text and "_i1" not in PLACED.compile().text
    assert not plan.warnings


def test_pieces_that_cannot_be_compared():
    # it is not known whether the plan computes the model, which is a warning and no error
    plan = Placement(Model(flat, {"tok": 8, "hidden": 4, "all": 32}), CHIPS, {"time": "tok:2"}).compile()
    assert "_i1: flatten" in plan.text
    assert ["was not compared" in p.message for p in plan.warnings] == [True]


def test_pieces_that_overlap():
    # compile writes the pieces out here, and only the rounds of a loop need ahead
    plan = (PLACED | {"time": "tok:2 ahead=1"}).compile()
    assert plan.text == (PLACED | {"time": "tok:2"}).compile().text
    assert [p.message for p in plan.warnings] == ["`ahead=1` changes nothing, because the pieces are written out"]


def test_too_many_pieces():
    with pytest.raises(ModelError, match="`tok` has 8 entries, so there are no 9 pieces of it"):
        (PLACED | {"time": "tok:9"}).compile()
