# The files behind a plan

What you write in Python becomes text: a model, a topology and a placement, and the plan that is made from them. Python hides these files, and you can do without them. They are useful

- **if an agent or a person [changes a plan](plan/change.md).** It is a text with one step in each line, and [`plan.same`](comparing.md) says whether it still computes the model;
- **from another language,** or without Python: the command `moonlet` needs only the files;
- **for the other tools,** such as [`moonlet split`](commands/split.md), which makes a program for each device;
- **to read exactly** what a device does.

This saves those of [Getting started](getting-started.md):

```python
    folder = Path("mlp")
    folder.mkdir(exist_ok=True)
    model.save(folder / "mlp.logical.moonlet")
    chips.save(folder / "two-chips.topo.moonlet")
    placement.save(folder / "split-ffn.place.moonlet")
    placement.compile().save(folder / "plan.system.moonlet")
```

The folder `mlp` then has:

<!-- run:
cp crates/frontend/python/examples/small_mlp.py crates/frontend/python/examples/files.py .
python files.py && cd mlp
ls
-->
```console
mlp.logical.moonlet
plan.system.moonlet
split-ffn.place.moonlet
two-chips.topo.moonlet
```

| Ending | Python | Content |
|---|---|---|
| `.logical.moonlet` | `Model(…)` | [the model](files/model.md): what is computed |
| `.topo.moonlet` | `Topology(…)` | [the topology](files/topology.md): which devices there are, and what joins them |
| `.place.moonlet` | `Placement(…)` | [the placement](files/placement.md): what is divided over which devices |
| `.system.moonlet` | `placement.compile()` | [the plan](files/plan.md): what every device does |

`print(model)` shows the text without a file, and so it is with the topology and the placement. For the plan it is `print(plan.text)`, because `print(plan)` shows [what each device has and does](plan.md#without-a-browser).

`save` never replaces a file with something else, such as one that you changed: it raises `FileExistsError`, and `overwrite=True` replaces it. So if you change the model in Python and run this again, write `overwrite=True` or delete the old files.

## The same with commands

`moonlet compile` makes the plan from the other three, which can as well be written by hand. In the folder `mlp`, `moonlet compile . -o again.system.moonlet` needs no names, because there is one of each. The plan is the same as the one from Python, to the last letter, and `moonlet show again.system.moonlet --html again-mlp.html` draws it.

<!-- run:
moonlet compile . -o again.system.moonlet 2>&1 | diff - <(printf '%s\n' '.: model mlp, topology two-chips, placement split-ffn')
diff again.system.moonlet plan.system.moonlet && echo the same | diff - <(echo the same)
-->

<!-- run: moonlet show again.system.moonlet --html again-mlp.html 2>&1 | diff - <(printf '%s\n' 'again-mlp.html: open it in a browser') -->

[Run a plan from its files](files/run.md) goes on, and [Commands](commands.md) has all of them. The exact rules are in the [specification](../SPEC.md).
