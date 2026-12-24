# all_reduce: add the parts of a sum

Every chip has a part of a sum. After it, every chip has the whole sum:

```python
placement = Placement(model, chips, {"chip": "ffn"})
```

```console
$ cp crates/frontend/python/examples/small_mlp.py .
$ python -c '
> from small_mlp import compile, placement
> compile(placement).show("all-reduce.html")'
```

<!-- page: all-reduce.html -->

- **step 3**, before: `chip:m2` multiplies and sums over the axis `ffn/chip`, of which each chip has only half. So its `mlp.p` is a part of the sum. That is what the striped sheets mean.
- **step 4**: `nvswitch:ar1` adds the two parts, and `mlp` arrives on both chips. Both parts have the full shape, so a chip sends as much as if it had all of `mlp.p`.

The reason is `{"chip": "ffn"}` in the placement. Click on `mlp`: its details show the parts and the sum, and why the line is there.

What a sum over several levels does is in [Rules for the communication](../../placements/communication.md#in-which-order).
