# Tensor parallel attention, as PyTorch divides it

A layer with attention and an MLP runs on two ranks. Each has half of the heads and half of `ffn`. Here are its code, the same as a model, and the names that join the two.

## The PyTorch code

This is from [`attention.py`](../../examples/llama-mlp/attention.py). `heads` is the number of heads on this rank, and `add_up` is the `all_reduce`:

```python
    def attention(self, x):
        tok, heads = x.shape[0], HEADS // self.ranks
        q = self.q_proj(x).view(tok, heads, HD).transpose(0, 1)
        k = self.k_proj(x).view(tok, heads, HD).transpose(0, 1)
        v = self.v_proj(x).view(tok, heads, HD).transpose(0, 1)
        scores = q @ k.transpose(1, 2) / math.sqrt(HD)
        later = torch.ones(tok, tok, dtype=torch.bool).triu(1)
        seen = F.softmax(scores.masked_fill(later, -math.inf), dim=-1)
        y = (seen @ v).transpose(0, 1).reshape(tok, heads * HD)
        return self.add_up(self.o_proj(y))

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.add_up(self.down_proj(F.silu(self.up_proj(x))))
```

## The same as a model

This is from [`attention_plan.py`](../../examples/llama-mlp/attention_plan.py):

```python
class Layer[hidden, head, hd, ffn](Params):
    q: {head, hd, hidden}
    k: {head, hd, hidden}
    v: {head, hd, hidden}
    o: {hidden, head, hd}
    up: {ffn, hidden}
    down: {hidden, ffn}


def layer[tok, hidden, head, hd, ffn, t](
    x: {tok, hidden}, p: Layer[hidden, head, hd, ffn], scale: float
) -> {tok, hidden}:
    q = dot(x, p.q, over=hidden)
    k = rename(dot(x, p.k, over=hidden), tok, to=t, until=tok)
    v = rename(dot(x, p.v, over=hidden), tok, to=t, until=tok)
    seen = softmax(dot(q, k, over=hd) * scale, over=t)
    x = x + dot(dot(seen, v, over=t), p.o, over=(head, hd))
    return x + dot(silu(dot(x, p.up, over=hidden)), p.down, over=ffn)


# the sizes of the whole layer, not of a rank
model = build(layer, {"tok": 5, "hidden": 8, "head": 4, "hd": 3, "ffn": 20}, scale=3**-0.5)
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": ["head", "ffn"]})
```

`Params` is from `moonlet.weights`, and makes [a group of weights](../models/groups.md).

| PyTorch | Model |
|---|---|
| `self.q_proj(x).view(tok, heads, HD)` | `q: {head, hd, hidden}`: the weight has an axis for the heads from the start, so nothing is taken apart |
| `transpose`, `reshape` | nothing, because axes have names |
| `masked_fill(later, -math.inf)` | `until=tok`: each token sees only those up to itself. `t` is [a second name for `tok`](../examples/attention.md#the-model) |
| `/ math.sqrt(HD)` | the setting `scale`, which is `3**-0.5` |

**The placement is a list,** because attention has no `ffn` and the MLP has no `head`: `{"chip": ["head", "ffn"]}`. For attention alone, it is `{"chip": "head"}`. If the heads do not come out even, such as 5 on 2 chips, `compile` [pads them](../placements/uneven.md).

## The names

In PyTorch, a weight has the heads and the cells of a head in one dimension. `head·hd` says so, with the one that counts most first:

```python
names = {
    "q_proj.weight": "p_q[head·hd, hidden]",
    "k_proj.weight": "p_k[head·hd, hidden]",
    "v_proj.weight": "p_v[head·hd, hidden]",
    "o_proj.weight": "p_o[hidden, head·hd]",
    "up_proj.weight": "p_up[ffn, hidden]",
    "down_proj.weight": "p_down[hidden, ffn]",
}
```

`Recorder(folder, layer, names=names, cells=True)` gets them ([more](names.md)). `p_q` is the weight `q` in the group `p`. The whole weights for `inputs=` have the axes of the plan: `weight.unflatten(0, (HEADS, HD))`.

Then `plan.follow` compares the recording with the plan, and prints:

<!-- run:
cp -r examples/llama-mlp my-layer && cd my-layer
python attention_plan.py run/attention
-->
```console
matches
```

## If the model has the weights as PyTorch has them

With `q_proj: {qs, hidden}`, the model takes `qs` apart itself. Then `names` needs no `head·hd`:

```text
q = unflatten(dot(x, q_proj, over=hidden), qs, to=(head, hd), sizes=(4, ...))
```

No input has the axis `head` now, so the placement names the axis of each weight: `{"chip": ["qs", "ks", "vs"]}`. If one is missing, the result is still right, but every chip has all of that weight.

## Next

[Record a run](record.md) with your own layer. What the devices do in an attention: [Attention, divided by heads](../examples/attention.md).

Try it: `cd examples/llama-mlp && python attention_plan.py run/attention`, [the whole file](../../examples/llama-mlp/attention_plan.py)
