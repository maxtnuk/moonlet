# A bias that is added twice

A matrix product is divided over two chips, and each has a part of the sum. If the bias `b` is added before the parts are added up, it counts twice. People [reported this](https://github.com/pytorch/pytorch/issues/172485) for a real library.

This is the model, which says nothing about parts:

```python
def layer[tok, h, c](x: {tok, h}, W: {h, c}, b: {c}) -> {tok, c}:
    s = dot(x, W, over=h)
    return s + b


model = build(layer, {"tok": 4, "h": 6, "c": 3})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "h"})
```

The [file](../../crates/frontend/python/examples/bias.py) runs its plan, and then makes the mistake by hand:

```console
$ cp crates/frontend/python/examples/bias.py .
$ python bias.py
the plan: True
the mistake: False
too much: [1.346 0.781 0.264] the bias: [1.346 0.781 0.264]
refused: O3: a partial sum must be reduced before it is read
```

```python
    # the mistake: each chip adds b to its part of the sum, and then the parts are added up
    parts = [x[:, half] @ W[half] + b for half in (slice(0, 3), slice(3, 6))]
    wrong = sum(parts)
    print("the mistake:", np.allclose(wrong, x @ W + b, atol=1e-5))
    print("too much:", np.round((wrong - y)[0], 3), "the bias:", np.round(b, 3))
```

The shapes are right, and PyTorch would run it. Every number of the result is too large by the bias.

## What the plan does

The compiler adds the parts up first:

<!-- page: bias.html at step 1 -->

- **step 1**: a `matmul` makes `s.p`, a part of the sum on each chip: the striped sheets. In the mistake, each chip adds all of the bias to its part.
- **step 2**: an `all_reduce` adds the parts. In the mistake, it adds the two biases too.
- **step 3**: an `add` of `b` to the whole `s`, once.

You did not write this order. A part of a sum and a whole value cannot be added, so the `all_reduce` has to come before.

## If the plan is wrong

A plan can also be written or changed by hand, or by another program. This one adds the bias too early, and `Plan.of` does not accept it:

```python
    try:
        Plan.of(Path("examples/reported-bugs/scalar-added-too-often/wrong.system.moonlet"))
    except ModelError as e:
        print("refused:", e.problems[0].message.split(": {")[0])
```

A partial sum is what one chip has before the `all_reduce`, and `O3` is the name of [the rule](../../SPEC.md#3-rules). `print(e)` also shows the line of the plan, and [what each of its values is](../plan/states.md).

The wrong plan was written by hand after the report, and is not code of that library. The [other reported mistakes](../../examples/reported-bugs/README.md) include two that this check does not find.
