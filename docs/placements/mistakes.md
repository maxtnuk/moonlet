# Mistakes in a placement

`Placement` compares itself with the model and the devices at once. It shows all mistakes together, at the entries of the dictionary in your file:

```console,wrap
$ cp crates/frontend/python/examples/small_mlp.py .
$ sed 's/"chip": "ffn"/"chip": "fnn", "chipp": "hidden"/' small_mlp.py > wrong.py
$ python wrong.py 2>&1 | tail -8
wrong.py:27:47: there is no axis fnn in mlp
  | placement = Placement(model, chips, {"chip": "fnn", "chipp": "hidden"})
  |                                               ^^^
  help: did you mean ffn?
wrong.py:27:54: the topology has no level chipp to divide something over. It has chip (2)
  | placement = Placement(model, chips, {"chip": "fnn", "chipp": "hidden"})
  |                                                      ^^^^^
  help: did you mean chip?
```

## If a step cannot be divided

An entry can be right and still not possible for a step of the model. `compile` finds this. It shows the line of the model, and says what to do instead:

```python
"""Two axes become one, and the wrong one of them is divided."""

from moonlet.model import build
from moonlet.ops import flatten, silu
from moonlet.placement import Placement, compile
from moonlet.topology import Topology


def joined[tok, head, hd, hidden](x: {tok, head, hd}) -> {tok, hidden}:
    return silu(flatten(x, (head, hd), to=hidden))


model = build(joined, {"tok": 8, "head": 2, "hd": 4})
chips = Topology("chip").group("node", 2, "nvswitch")

if __name__ == "__main__":
    compile(Placement(model, chips, {"chip": "hd"}))
```

```console,wrap
$ cp crates/frontend/python/examples/joined.py .
$ python joined.py 2>&1 | tail -5
joined.py:10:17: joined: the placement does not fit flatten: hd is split, but head counts more and is not split into single cells, so a device would have several separate runs of cells, in 'hidden = flatten x {head, hd → hidden}'
  | return silu(flatten(x, (head, hd), to=hidden))
  |             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  help: divide head instead of hd
  divided in joined.py:17: "chip": "hd"
```

Two axes are put together here, and the first one counts more. With `hd` divided, a chip would have a bit of every head, and not one run of the entries. With `head` divided, it has whole heads.

## What works but was probably not meant

`compile` gives a Python warning, `PlanWarning`, at your line. For example, 4 entries over 8 chips are computed twice:

```console,wrap
$ sed 's/"chip": "ffn"/"chip": "hidden"/; s/"node", 2/"node", 8/' crates/frontend/python/examples/small_mlp.py > twice.py
$ python twice.py 2>&1 >/dev/null | sed "s|^$PWD/||"
twice.py:30: PlanWarning: hidden has 4 entries for 8 chips, so 2 chips each do the same work
  in twice.py:27:47
  | placement = Placement(model, chips, {"chip": "hidden"})
  |                                               ^^^^^^
  help: every chip gets a piece of tok or ffn: "chip": "tok"
  plan = compile(placement)
```

The plan is right. If you want it like this, `warnings.filterwarnings("ignore", category=PlanWarning)` hides the warning, with `PlanWarning` from `moonlet.errors`. It stays in `plan.warnings`.

## What is no mistake

- [Something is gathered](../placements.md#if-the-compiler-gathers-something) that you did not ask for. The plan is right.
- [A size does not come out even](uneven.md), such as 5 tokens over 2 chips. The compiler adds zeros, and they are in no result.

Errors are of the type `ModelError`, from `moonlet.errors`. A program that tries many placements [can catch them](../python/estimate.md).

## Next

[Read a plan](../plan.md).
