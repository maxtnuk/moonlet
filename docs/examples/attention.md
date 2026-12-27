# Attention, divided by heads

Two heads on two chips. The model is ordinary attention, in which each token sees itself and those before it, written by hand.

This is the model, with the devices and the placement:

```python
class Attn[hidden, head, hd](Params):
    q: {hidden, head, hd}
    k: {hidden, head, hd}
    v: {hidden, head, hd}
    o: {head, hd, hidden}


def attention[tok, hidden, head, hd, t](
    x: {tok, hidden},
    p: Attn[hidden, head, hd],
    scale: float,
) -> {tok, hidden}:
    q = dot(x, p.q, over=hidden)
    # the tokens that are looked at: the same ones, under another name
    k = rename(dot(x, p.k, over=hidden), tok, to=t, until=tok)
    v = rename(dot(x, p.v, over=hidden), tok, to=t, until=tok)
    seen = softmax(dot(q, k, over=hd) * scale, over=t)
    return dot(dot(seen, v, over=t), p.o, over=(head, hd))


# four numbers for each head, so the scores are divided by the square root of 4
sizes = {"tok": 6, "hidden": 8, "head": 2, "hd": 4}
model = Model(attention, sizes, scale=sizes["hd"] ** -0.5)
chips = Topology("chip").group("node", 2, "nvswitch")
# each chip gets one head
placement = Placement(model, chips, {"chip": "head"})
```

`Attn` is [a group](../models/groups.md) with the four weights, and `Params` is from `moonlet.weights`.

With random numbers, on two chips, and next to it the same formula in NumPy on one device, this prints the shape of the result and whether both are the same:

<!-- run:
cp crates/frontend/python/examples/attention.py .
python attention.py
-->
```console
(6, 8) True
```

The result has 6 tokens with 8 numbers each.

## The model

- **Why `rename`?** Every token looks at the others, so the scores need the tokens twice: once those that look, `tok`, and once those that are looked at. No value can have the same axis twice, so `k` and `v` call it `t`. `t` stands in the brackets of the function, and gets no size in `Model`: it has that of `tok`.
- **`until=tok`** hides the later tokens. Without it, every token sees all. [What is possible with it](../models/operations.md#what-until-does).
- **Dividing by the square root.** The name of an axis is not a number that you can compute with. So the factor is a *setting*, `scale`, and `Model` gets its value: `4 ** -0.5`, which is one divided by the square root of 4.
- **Back to the axes of `x`.** After the product with `v`, a token has the axes `head` and `hd`. The product with `p.o` sums over both and gives `hidden`, so that the result can be added to `x`. If your attention has one head and no such weight, and `hd` is as large as `hidden`, `rename(y, hd, to=hidden)` does it.

## The placement

One line, `{"chip": "head"}`, divides all four weights: each chip has those of one head. `x` has no heads, so both chips have all of it.

<!-- page: attention.html at step 3 -->
![Each chip reads all of x and computes the scores of one head. The last product gives each chip a part of the sum over the heads, and one all_reduce adds the two.](../images/heads.svg)

- **step 1**: a `matmul` each for `q`, `k_k` and `v_v`. They stand one above the other, because [none needs the result of another](../plan/times.md#what-could-run-together).
- **step 3**: a `matmul` makes the scores, `seen_dot`. Each chip has the square of `tok` and `t` for its own head.
- **step 6**: `softmax` makes `seen` from them, along `t`.
- **step 9**: an `all_reduce` adds the parts of the two heads.

A head needs nothing from another head until the last product, which sums over the heads. So there is one `all_reduce`, of the size of the result: 6 × 8 numbers of 4 bytes are 192 bytes from each chip. With more than two chips, how much a chip really sends [depends on the algorithm](../plan/compare.md#what-they-send).

## Next

- For four heads on four chips, write `"head": 4` in the sizes and `.group("node", 4, "nvswitch")` in the topology, and give `q`, `k`, `v` and `o` four heads.
- PyTorch code with `view` and `masked_fill`, and weights as in `nn.Linear`: [the same layer as a model](../pytorch/attention.md), compared with a run.
- `moonlet.layers` has [an attention that is ready](../models/layers.md#layers-that-are-ready).
- [A cache of keys and values](cache.md) computes one token after the other.

Try it: `python crates/frontend/python/examples/attention.py`, [the whole file](../../crates/frontend/python/examples/attention.py)
