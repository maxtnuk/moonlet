# Write a placement

A placement says which axis of the model is divided over which level of the devices:

```python
placement = Placement(model, chips, {"chip": "ffn"})
```

- **`{"chip": "ffn"}`** divides the axis `ffn` over the chips. Every input that has this axis is cut: with two chips, each gets 8 of the 16 entries.
- **An input without the axis** is not divided, and every chip has all of it. Here this is `x`.
- **Without the dictionary**, nothing is divided, and every chip computes everything.

`compile(placement)` makes the plan. `print(placement.shape("up"))` says what one chip has of an input.

## Which axis?

You can divide almost any axis; [`compile` says](placements/mistakes.md#if-a-step-cannot-be-divided) if a step cannot do it. The result stays the same, and the compiler adds the communication that is needed for it. What that is depends on the axis:

| The axis | What follows |
|---|---|
| is summed over, as `ffn` in `dot(wide, down, over=ffn)` | each chip has a part of the sum, and an `all_reduce` adds the parts |
| is in the result, as `tok` | each chip has a piece of the result, and an `all_gather` joins the pieces |
| is one that `softmax` goes along | it needs the whole axis, so an `all_gather` comes before it |

An axis can do several of these, one after the other: `hidden` is summed over in the first line of the model, and is in the result of the second one.

Moonlet does what the placement says, and looks for no better one. If it cannot do it, it says why, and stops.

## Two axes

- **Two axes that never meet in one value,** as `head` in [attention with several heads](examples/attention.md) and `ffn` in the layer after it: a list, `{"chip": ["head", "ffn"]}`. First the chips divide the one, and later the other.
- **Two axes that do meet,** as `tok` and `ffn` in `wide`: each over [a level of its own](placements/levels.md). A list works for them too, but the compiler has to gather one of the two.

## If the compiler gathers something

`softmax` needs all of the axis that it goes along. If you divide this axis, the compiler gathers it, which you may not expect. `plan.gathers` has every such place:

```python
"""A model with a step that needs all of the divided axis."""

from small_mlp import chips

from moonlet.model import build
from moonlet.ops import softmax
from moonlet.placement import Placement, compile


def scores[tok, hidden](x: {tok, hidden}) -> {tok, hidden}:
    return x + softmax(x, over=hidden)


model = build(scores, {"tok": 8, "hidden": 6})

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": "hidden"}))
    print(*plan.gathers)
    plan.show("scores.html")
```

```console,wrap
$ cp crates/frontend/python/examples/small_mlp.py .
$ cp crates/frontend/python/examples/scores.py .
$ python scores.py
scores.py:11:16: note: scores: 'softmax = softmax over hidden (x)' cannot read the pieces of x, so hidden is gathered over chip. Each chip receives 96 bytes and holds 192
  | return x + softmax(x, over=hidden)
  |            ^^^^^^^^^^^^^^^^^^^^^^^
  help: to write it in the placement: "x ->": "whole"
```

<!-- page: scores.html at step 1 -->

- **step 1**: an `all_gather` gives each chip all of `x`.
- **step 3**: the `add` works on pieces again.

**This is no mistake.** The plan is right as it is. To send less, divide another axis. To say that you want it, add `"x ->": "whole"` to the dictionary, and `gathers` is empty ([more](placements/gathering.md)). This needs a name: for `softmax(dot(…))`, write `b = dot(…)` in a line of its own first, and then `"b ->"`.

## Next

With more than one group of devices: [Divide over several levels](placements/levels.md). Otherwise [read the plan](plan.md), or [run it](running.md) at once.

Layers on different nodes, sizes that do not come out even, and results that stay divided are under [More ways to divide](advanced/placements.md). Which of two placements is better is under [Compare and make faster](advanced/faster.md).
