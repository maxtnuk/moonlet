# A bias added twice in LitGPT

[A bias that is added twice](bias-twice.md) shows the mistake in a few new lines. Here it is in a library, LitGPT, whose file [`tp.py`](https://github.com/Lightning-AI/litgpt/blob/5eb8e7c8be7a6c9421f6443c6a2494253ccca26d/litgpt/generate/tp.py) divides a model over several GPUs. The mistake was known before: Moonlet did not find it first.

These are two lines of LitGPT, at commit `5eb8e7c8`. The first is the end of the MLP of Pythia, and the second runs after it:

```py
        return self.proj(x)  # model.py:815
    return all_reduce(outs, "sum", list(range(world_size)))  # tp.py:81
```

Each chip has a part of the weight of `proj`, but all of its bias. So `proj` adds the bias on each chip, and then the parts are added up.

## Find it

The model says what the MLP computes, and `ffn` is divided. `act` stands for the function `gelu`:

```python
def mlp[b, tok, hidden, ffn](x: {b, tok, hidden}, up: {ffn, hidden}, up_bias: {ffn}, down: {hidden, ffn}, down_bias: {hidden}) -> {b, tok, hidden}:
    h = act(dot(x, up, over=hidden) + up_bias)
    return dot(h, down, over=ffn) + down_bias


model = Model(mlp, {"b": 1, "tok": 5, "hidden": 6, "ffn": 12})
chips = Topology("chip").group("node", 2, "nvlink")
plan = Placement(model, chips, {"chip": "ffn"}).compile()
```

The [recording](../pytorch/record.md) is of LitGPT itself, with one small layer and random weights. `plan.follow` compares it with the plan, and prints:

<!-- run:
cp -r examples/pytorch-bugs/litgpt my-litgpt && cd my-litgpt
python plan.py run/wrong
-->
```console,wrap
different
  rank 0 1, model.py:815: `add` of `down_bias` and `dot.p`, before the ranks added up their parts
    note: the `all_reduce` in tp.py:81 adds `down_bias` 2 times
  help: add `down_bias` after the `all_reduce` in tp.py:81
```

The answer names both lines from above. `down_bias` is the bias of `proj`, and `dot.p` a part of the sum.

## The right program

For the second run, [`record.py`](../../examples/pytorch-bugs/litgpt/record.py) takes the bias out of `proj`, and adds it after the `all_reduce`:

```python
def bias_after_the_sum(mlp):
    bias, mlp.proj.bias = mlp.proj.bias, None
    mlp.register_forward_hook(lambda module, inputs, y: y + bias)  # after the all_reduce, which is a hook too
```

The answer for its recording:

<!-- run: python plan.py run/fixed -->
```console,wrap
matches, if `act` is what `gelu` computes
  note: the inside of `gelu` (record.py:30) was not compared. It was called with `x[1, tok, ffn]`, `approximate='none'`, and gave `[1, tok, ffn]`
```

The condition is there because [the inside of `gelu`](../pytorch/function.md) is not compared.

<!-- page: litgpt.html at step 5 -->

- **step 4**: a `matmul` makes `dot.p` on each chip, on the page `dot` with *value 1 of 2 parts*.
- **step 5**: the `all_reduce` adds the two parts.
- **step 6**: an `add` of `down_bias`, once.

## Two more in the same file

A Gemma of one layer has no bias, but the answer for its recording shows two other mistakes:

<!-- run: cd gemma && python plan.py run/wrong -->
```console,wrap
different
  rank 0: 24 of 24 cells of `k` are not those of `inputs/k.npy`: at [head 0, hd 0, hidden 0] 0.17501404881477356 and not -0.44179409742355347
  rank 0: 24 of 24 cells of `v` are not those of `inputs/v.npy`: at [head 0, hd 0, hidden 0] -0.44179409742355347 and not -0.09301632642745972
  rank 1: 24 of 24 cells of `q` are not those of `inputs/q.npy`: at [head 1, hd 0, hidden 0] 0.08989324420690536 and not 0.17501404881477356
  rank 1: 24 of 24 cells of `k` are not those of `inputs/k.npy`: at [head 1, hd 0, hidden 0] -0.09301632642745972 and not 0.08989324420690536
  rank 0 1, model.py:157: `x_lookup` is multiplied by 1.7320507764816284, and by 2.449489742783178 in the plan
    note: the `all_reduce` at tp.py:81 gets what comes from this
```

- **The cells.** `q`, `k` and `v` are one joined weight, and it is cut as a whole. So rank 0 gets all of `q`, and no `v`. This needs `inputs=`, [the whole weights](../pytorch/weights.md): without them, the most that the answer can be is `matches, if the inputs have the cells that the run says`.
- **The factor.** Gemma multiplies the embedding by the root of its width, 6 here. `tp.py` also divides the width in the settings, so it is the root of 3.

With both corrected, each of the three is followed through the product with the joined weight, to the place where they are cut apart again:

<!-- run: python plan.py run/fixed -->
```console,wrap
matches, if `act` is what `gelu` computes
  note: the inside of `gelu` (record.py:30) was not compared. It was called with `x[1, tok, ffn]`, `approximate='tanh'`, and gave `[1, tok, ffn]`
```

## The report

[litgpt#1663](https://github.com/Lightning-AI/litgpt/issues/1663) reported wrong text on 2024-08-08. [litgpt#2357](https://github.com/Lightning-AI/litgpt/pull/2357) named all three causes on 2026-10-14, with a correction. Both were open on 2026-12-25.

That correction keeps the bias on the first GPU, and has zeros on the others. The numbers are right too, but `plan.follow` does not confirm this form.

`record.py` says how to record the runs again with your own copy of LitGPT.

Try it: `cd examples/pytorch-bugs/litgpt && python plan.py run/wrong`, [the whole file](../../examples/pytorch-bugs/litgpt/plan.py)
