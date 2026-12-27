# A mixture of experts

Every token goes through two of eight experts, and each of two chips has four of them. The model can be written in two ways that give the same values. What the chips compute is not the same, and nothing in the result shows it.

These are the two models:

```python
@op(
    "share{*, over}, x{*, hid}, gate{over, wide, hid}, up{over, wide, hid}, down{over, hid, wide} "  # goes in
    "-> {*, hid} sum over, sum wide, whole hid"  # comes out
)
def experts(
    share: Tensor,
    x: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    *,
    over: Axis,
    hid: Axis,
    wide: Axis,
): ...


# every expert computes every token, and the share of most of them is 0
def every[tok, hidden, route, expert, ffn](
    x: {tok, hidden},
    p: Moe[route, expert, ffn, hidden],
) -> {tok, hidden}:
    e = p.experts
    best = top_softmax(dot(x, p.router, over=hidden), over=route, n=2)
    share = rename(best, route, to=expert)
    wide = silu(dot(x, e.gate, over=hidden)) * dot(x, e.up, over=hidden)
    return dot(wide * share, e.down, over=(expert, ffn))


# an operation of its own leaves out the experts with the share 0
def chosen[tok, hidden, route, expert, ffn](
    x: {tok, hidden},
    p: Moe[route, expert, ffn, hidden],
) -> {tok, hidden}:
    e = p.experts
    best = top_softmax(dot(x, p.router, over=hidden), over=route, n=2)
    share = rename(best, route, to=expert)
    return experts(share, x, e.gate, e.up, e.down, over=expert, hid=hidden, wide=ffn)
```

- **`Moe`** is [a group](../models/groups.md) with all weights.
- **`top_softmax`** gives the shares of the two best experts of a token, and 0 for the others. It needs the scores of all experts. So their axis has a name of its own, `route`, until the choice is made, and dividing `expert` does not divide it.
- **`every`** computes every expert for every token, and multiplies by the shares, most of which are 0.
- **`chosen`** uses an operation of its own, `experts`, which leaves out those with the share 0. `op` says which axes go in and come out, and `sum over` that a chip with some of the experts has a part of the sum ([more](../models/own-operations.md)).

Run on two chips, each gives a result of the right shape, the same as NumPy:

<!-- run:
cargo build -q --manifest-path examples/moe/Cargo.toml --target-dir moe-target
cp crates/frontend/python/examples/experts.py .
python experts.py
-->
```console
every (6, 8) True
chosen (6, 8) True
```

The devices need a program of their own for this, because `experts` is not one of Moonlet's operations.

## What the chips do

The placement of both is the same line, `{"chip": "expert"}`, and so is the communication: one `all_reduce` of 192 bytes.

<!-- page: moe-every.html at step 8 -->

- **step 7**: a `mul` ends `wide`, for all 6 tokens and its 4 experts.
- **step 8**: a `mul` with the `share`. Most of them are 0, and that work was for nothing.
- **step 10**: an `all_reduce` adds what the experts of the two chips gave.

In the other plan, one step does the work of these:

<!-- page: moe-chosen.html at step 4 -->

- **step 4**: `experts` computes only what was chosen.
- **step 5**: the same `all_reduce` as before.

## How much work

`every` computes 6 × 4 = 24 pairs of a token and an expert on each chip. The program of the devices counts how many `chosen` computes:

<!-- run:
export SHOW_WORK=1
python experts.py 2>&1 | grep ^experts | sort
-->
```console
experts 0 to 3: 5 of 24 pairs of a token and an expert computed
experts 4 to 7: 7 of 24 pairs of a token and an expert computed
```

Together these are the 12 that are needed, and not 48. How they fall on the chips depends on the tokens.

**The price of `chosen`:** its formula is now in the program of the devices and not in the model, so nothing that compares a plan with a model or a PyTorch program can look inside.

The [README of the example](../../examples/moe/README.md) has a third way, in which the weights travel instead of the results, and the definition of `experts`.
