"""What of Python a model function may have. The rest is refused, also in branches that are not taken.

PYTEST_DONT_REWRITE: pytest would load another `assert` than the file has.
"""

from helpers import fails

from moonlet.ops import silu

# fmt: off


def lines[tok, hidden](x: {tok, hidden}, big: bool):
    x += x
#   ^^^^^^ `+=` and the like cannot be used, because a value never changes
#   help: write `x = x + y`: that makes a new value and calls it `x`
    print(x)
#   ^^^^^^^^ this line has no effect on the model: its value is not used
#   help: only assignments, `return`, `if` and `for` can be lines of a model function
    y = [silu(x) for i in range(2)]
#       ^^^^^^^^^^^^^^^^^^^^^^^^^^^ a list with `for` inside cannot be used
#       help: write a `for` loop
    if big:
        while True:
#       ^^^^^^^^^^^ `while` cannot be used
#       help: write a `for` loop over `range(…)` or over the layers
            break
    assert big
#   ^^^^^^^^^^ `assert` cannot be used
#   help: check settings before calling `build`
    x.data = x
#   ^^^^^^ only names can be assigned to
#   help: values do not change. To replace entries of a tensor, use `put`
    a = b = x
#   ^^^^^^^^^ `a = b = …` cannot be used
#   help: write one line for each name
    return x


# fmt: on


def test_mistakes(mistakes):
    mistakes({lines: {"big": False}})


def test_very_long_formula(written):
    _, m = written("long", "def f[tok](x: {tok}):\n    return " + " + ".join(["x"] * 3000) + "\n")
    fails("nested too deeply", f=m.f)
