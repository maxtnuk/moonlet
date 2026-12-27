"""The table `names=` of `moonlet.torch.Recorder`. These tests need no PyTorch."""

import pytest

from moonlet._recorded_names import Name, Table, plain


@pytest.mark.parametrize(
    ("left", "right", "own", "input_"),
    [
        ("up.weight", "up", "up.weight", Name("up")),
        ("up.weight", "up", "up_weight", None),
        ("up.weight", "up[ffn, hidden]", "up.weight", Name("up", ("ffn", "hidden"))),
        ("n", "n[]", "n", Name("n", ())),
        ("q.weight", "q[heads·hd, hidden]", "q.weight", Name("q", ("heads·hd", "hidden"))),
        ("q.weight", "q[ heads * hd,hidden ]", "q.weight", Name("q", ("heads·hd", "hidden"))),
        ("l.{layer}.q", "q[kv·g·hd, h]", "l.4.q", Name("q@4", ("kv·g·hd", "h"))),
        ("l.{layer}.up.weight", "l_up", "l.12.up.weight", Name("l_up@12")),
        ("l.{layer}.up.weight", "l_up[ffn, hidden]", "l.0.up.weight", Name("l_up@0", ("ffn", "hidden"))),
        ("l.{layer}.up.weight", "up{layer}", "l.3.up.weight", Name("up3")),
        ("l.{layer}.up.weight", "l_up", "l.x.up.weight", None),
        ("l.{layer}.e.{e}.w", "l_e{e}@{layer}", "l.3.e.5.w", Name("l_e5@3")),
        ("l.{layer}.e.{layer}.w", "w", "l.3.e.5.w", None),
        ("l.{layer}.e.{layer}.w", "w", "l.3.e.3.w", Name("w@3")),
    ],
)
def test_a_row(left, right, own, input_):
    assert Table({left: right}).of(own) == input_


@pytest.mark.parametrize(
    ("names", "says"),
    [
        ({"up": "the up"}, "`up` is `the up`, and not the name of an input"),
        ({"up": "up[a"}, "`up` is `up[a`, and not the name of an input"),
        ({"q": "q[heads hd, hidden]"}, "`q` is `q[heads hd, hidden]`, and `heads hd` is not the name of an axis. A comma stands between"),
        ({"q": "q[heads·, hidden]"}, "`heads·` is not the name of an axis"),
        ({"q": "q[·]"}, "`·` is not the name of an axis"),
        ({"q": "q[(heads·hd), hidden]"}, "`(heads·hd)` is not the name of an axis"),
        ({"q": "q[heads×hd, hidden]"}, "`·` or `*` between the axes of one dimension"),
        ({"l.{layer}": "up@{l}"}, "`{l}` is in `up@{l}` and not in `l.{layer}`"),
        ({"l.{a}.{b}": "up@{a}"}, "`up@{a}` does not say where the number `{b}` of `l.{a}.{b}` is"),
    ],
)
def test_a_row_that_is_wrong(names, says):
    with pytest.raises(ValueError) as e:
        Table(names)
    assert says in str(e.value)


def test_two_rows_for_one_tensor():
    with pytest.raises(ValueError, match=r"`names`: `l\.0` is both `l\.\{k\}` and `l\.0`"):
        Table({"l.{k}": "a", "l.0": "b"}).of("l.0")


def test_rows_for_nothing():
    assert Table({"l.{k}": "a", "x": "b"}).without(["l.7", "y"]) == ["x"]


def test_a_name_in_a_line_and_in_a_file():
    assert plain("batch.the ids/1") == "batch.the_ids_1"
