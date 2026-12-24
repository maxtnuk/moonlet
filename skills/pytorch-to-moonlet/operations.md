# From PyTorch to a model file

Each part has PyTorch first and then a model file, with the same function names. All pairs have been compared on random numbers. If your line is not here, look for it under [what is not there](#what-is-not-there) before you invent something.

- [How a file is written](#how-a-file-is-written)
- [Products and shapes](#products-and-shapes)
- [Functions of each cell](#functions-of-each-cell)
- [Sums, norms, softmax](#sums-norms-softmax)
- [Attention](#attention)
- [Rotary positions](#rotary-positions)
- [Tables, caches, choosing](#tables-caches-choosing)
- [Masks from numbers](#masks-from-numbers)
- [Neighbours along an axis](#neighbours-along-an-axis)
- [Layers and tokens one after the other](#layers-and-tokens-one-after-the-other)
- [What is not there](#what-is-not-there)

## How a file is written

```text
dim tok:5, hidden:6, ffn:7, layer:2

params Mlp:
  up    : {ffn, hidden}
  down  : {hidden, ffn}
  scale : {hidden}

block(x, p):
  wide = silu(x *[hidden] p.up)
  return x + (wide *[ffn] p.down) * p.scale

net(x : {tok, hidden}, first : Mlp, p : Mlp over layer):
  x = block(x, first)
  return repeat block over layer (x, p)
```

- **Shapes** are axes with names. The order in `{ffn, hidden}` is that of the file with the weight, and nothing else depends on it. An axis has one size in the whole file: a second axis of another size, or a value that needs an axis twice, takes another name.
- **An axis can have an upper bound**, `dim tok: ..11`, for calls with different numbers of tokens. Weights and layers cannot have it, and it cannot be cut, joined, flattened or unflattened.
- **Element types** stand after the shape: `ids : {tok} i32`, `p : Mlp bf16`. Without one it is `f32`. Nothing is converted by itself: `convert(x, to=f32)`.
- **`*[…]` next to `*`, `/`, `+` or `-`** can need parentheses: `(q *[hd] k) / 2`.
- **Numbers** are `0.5`, `1e-6`, `inf`, `size(hd)`, `sqrt(size(hd))` and what `* / + -` make of them. Not the logarithm: write the number.
- **Several results** each need a name: `return y, cache`, and not `return y * 2, cache`. An input can be a result too.
- **A result has its axes in some order**, that of the operation that made it, and `moonlet run` writes the cells so. `a *[s] b` and `outer(a, b)` have first what is left of `a`, then that of `b`, and `x[h=i]` has first the axes of `i`. `check.py` says it if the module has another order. Then exchange the two operands, or go through one axis: `unflatten(flatten(y, b, tok -> all), all -> b, tok)`.
- **Names** have letters, digits and `_`. Taken are `and`, `convert`, `cut`, `dim`, `flatten`, `join`, `over`, `params`, `rename`, `repeat`, `return`, `same`, `shift`, `unflatten`, `where`.

## Products and shapes

`transpose`, `permute`, `contiguous` and `unsqueeze` have no line of their own: axes have names and no place.

```python
def linear(x, w, b):                         # nn.Linear keeps {out, in}
    return F.linear(x, w, b)

def both(x, w):                              # any einsum: the axes that are gone from the result
    return torch.einsum("thd,ohd->to", x, w)

def bmm(a, c):                               # an axis that both have and that is not summed is paired
    return torch.bmm(a, c)

def outer_(x, y):                            # x.unsqueeze(-1) * y.unsqueeze(-2)
    return x[:, :, None] * y[:, None, :]

def heads(x):                                # view, then back
    b, d = x.shape
    y = x.view(b, 2, 3) * 2
    return y.transpose(1, 2).transpose(1, 2).reshape(b, d)

def halves(x):                               # chunk, split, narrow, x[..., 2:]
    a, rest = x.split([2, 4], dim=-1)
    return torch.cat((rest, a), dim=-1)

def evens(x):                                # one entry of an axis
    return x[..., 0::2] - x[..., -1:]

def copies(x):                               # repeat, expand, for a new axis
    return x.unsqueeze(1).expand(-1, 3, -1)

def stack(x, y):
    return torch.stack((x, y), dim=0)

def zeros(x):
    return torch.cat((torch.zeros_like(x), x), dim=0)
```

```text
dim tok:5, in:6, out:7, h:2, d:3, b:4, m:8, n:9, i:10, j:11, copy:3, one:1, two:2, far:4, long:10

linear(x : {tok, in}, w : {out, in}, b : {out}):
  return (x *[in] w) + b

both(x : {tok, h, d}, w : {out, h, d}):
  return x *[h, d] w

bmm(a : {b, m, h}, c : {b, h, n}):
  return a *[h] c

outer_(x : {b, i}, y : {b, j}):
  return outer(x, y)

heads(x : {b, in}):
  y = unflatten(x, in -> h, d) * 2
  return flatten(y, h, d -> in)

halves(x : {b, in}):
  a, rest = cut(x, in -> two, far)
  return join(rest, a, far, two -> in)

evens(x : {b, in}):
  pair = unflatten(x, in -> d, two)
  return pair[two=0] - x[in=-1]

copies(x : {b, in}):
  return outer(x, convert(position(copy) * 0 + 1, to=f32))

stack(x : {b, in}, y : {b, in}):
  ones = convert(position(one) * 0 + 1, to=f32)
  return join(outer(ones, x), outer(ones, y), one, one -> two)

zeros(x : {tok, in}):
  return join(x * 0, x, tok, tok -> long)
```

- `cut` names all parts, also those that nobody reads. The sizes are those of the parts in order.
- For equal parts that go through the same steps, an axis is shorter than `cut`: `unflatten(x, hd -> two, half)`, and `y[two=0]` for one of them.
- Most `repeat` and `expand` need no line: `x * y` spreads the side with fewer axes. If neither side has all axes of the other, use `outer(x, y)`, which pairs the axes that both have, and for a sum `outer(x, ones) + y`.

## Functions of each cell

There are `silu`, `exp`, `log`, `sqrt`, `cos`, `sin`, `maximum` and `minimum`. The rest are formulas of these. They hold for large cells too: `exp(x) / (exp(x) + 1)` would be infinite divided by infinite. Some call others from the same block: copy those too.

```python
def sigmoid(x):
    return torch.sigmoid(x)

def tanh(x):
    return torch.tanh(x)

def softplus(x):
    return F.softplus(x)

def relu(x):
    return F.relu(x)

def leaky(x):
    return F.leaky_relu(x, 0.1)

def clamp(x):
    return x.clamp(-0.5, 0.5)

def abs_(x):
    return x.abs()

def square(x):
    return x.pow(2) - x ** 3

def one_over(x):
    return 1 / (x.abs() + 1)

def rsqrt(x):
    return torch.rsqrt(x.pow(2) + 1e-6)

def gelu_tanh(x):                            # only approximate="tanh"
    return F.gelu(x, approximate="tanh")
```

```text
dim t:5, h:6

sigmoid(x : {t, h}):
  return exp(x * 0) / (exp(x * -1) + 1)

tanh(x : {t, h}):
  return sigmoid(x * 2) * 2 - 1

softplus(x : {t, h}):
  return maximum(x, 0) + log(exp(minimum(x, x * -1)) + 1)

relu(x : {t, h}):
  return maximum(x, 0)

leaky(x : {t, h}):
  return maximum(x, x * 0.1)

clamp(x : {t, h}):
  return minimum(maximum(x, -0.5), 0.5)

abs_(x : {t, h}):
  return maximum(x, x * -1)

square(x : {t, h}):
  return x * x - x * x * x

one_over(x : {t, h}):
  return exp(x * 0) / (abs_(x) + 1)

rsqrt(x : {t, h}):
  return exp(x * 0) / sqrt(x * x + 1e-6)

gelu_tanh(x : {t, h}):
  return x * sigmoid((x + x * x * x * 0.044715) * 2 * sqrt(2 / 3.141592653589793))
```

## Sums, norms, softmax

```python
def mean(x):
    return x - x.mean(-1, keepdim=True)

def two_axes(x):
    return x.sum(dim=(0, 1))

def largest(x):
    return x.max(-1).values - x.min(-1).values

def variance(x):                             # var and std divide by n - 1 if nothing else is said
    return x.var(-1)

def rms_norm(x, w):                          # see which eps, and whether it is w or 1 + w
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w

def layer_norm(x, w, b):
    return F.layer_norm(x, x.shape[-1:], w, b, eps=1e-5)

def group_rms(x, w):                         # a norm over each half of the last axis
    y = x.view(*x.shape[:-1], 2, 3)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
    return y.flatten(-2) * w

def normalize(x):                            # F.normalize: at least eps, not plus eps
    return F.normalize(x, dim=-1)

def soft(x):
    return F.softmax(x / 0.7, dim=-1) + F.log_softmax(x, dim=0)

def logsumexp(x):
    return torch.logsumexp(x, dim=-1)
```

```text
dim t:5, h:6, g:2, i:3

mean(x : {t, h}):
  return x - sum(x, over=h) / size(h)

two_axes(x : {t, g, i}):
  return sum(sum(x, over=t), over=g)

largest(x : {t, h}):
  return amax(x, over=h) + amax(x * -1, over=h)

variance(x : {t, h}):
  far = x - sum(x, over=h) / size(h)
  return sum(far * far, over=h) / (size(h) - 1)

rms_norm(x : {t, h}, w : {h}):
  return rmsnorm(x, over=h, eps=1e-6) * w

layer_norm(x : {t, h}, w : {h}, b : {h}):
  return rmsnorm(x - sum(x, over=h) / size(h), over=h, eps=1e-5) * w + b

group_rms(x : {t, h}, w : {h}):
  y = rmsnorm(unflatten(x, h -> g, i), over=i, eps=1e-6)
  return flatten(y, g, i -> h) * w

normalize(x : {t, h}):
  return x / maximum(sqrt(sum(x * x, over=h)), 1e-12)

soft(x : {t, h}):
  return softmax(x / 0.7, over=h) + log(softmax(x, over=t))

logsumexp(x : {t, h}):
  top = amax(x, over=h)
  return top + log(sum(exp(x - top), over=h))
```

- `rmsnorm` without `eps=` has 1e-5. Its `eps` is under the root, added to the mean of the squares.
- `softmax(…, dtype=torch.float32)` of a `bf16` value is `convert(softmax(convert(x, to=f32), over=t), to=bf16)`.
- A norm over two axes at once: flatten them first, then unflatten.

## Attention

```python
def causal(q, k, v):                         # triu(1) with -inf, is_causal=True, or a tril mask
    a = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    a = a + torch.full(a.shape[-2:], -math.inf).triu(1)
    return a.softmax(-1) @ v

def masked(q, k, v, mask):                   # a mask that is added: 0 and -inf
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

def grouped(q, k, v):                        # repeat_interleave of the heads of k and v, repeat_kv
    k = k.repeat_interleave(3, dim=0)
    v = v.repeat_interleave(3, dim=0)
    return F.scaled_dot_product_attention(q, k, v)
```

```text
dim head:6, kv:2, rep:3, tok:5, t:5, hd:4

causal(q : {head, tok, hd}, k : {head, tok, hd}, v : {head, tok, hd}):
  k = rename(k, tok -> t where t <= tok)
  v = rename(v, tok -> t where t <= tok)
  p = softmax((q *[hd] k) / sqrt(size(hd)), over=t)
  return p *[t] v

masked(q : {head, tok, hd}, k : {head, t, hd}, v : {head, t, hd}, mask : {tok, t}):
  p = softmax((q *[hd] k) / sqrt(size(hd)) + mask, over=t)
  return p *[t] v

grouped(q : {head, tok, hd}, k : {kv, t, hd}, v : {kv, t, hd}):
  q = unflatten(q, head -> kv, rep)
  p = softmax((q *[hd] k) / sqrt(size(hd)), over=t)
  return flatten(p *[t] v, kv, rep -> head)
```

- The two operands of `*[hd]` cannot both have `tok`, so one is renamed. In self-attention that is `k` and `v`, both to the same `t`.
- `where t <= tok` stands at `k` and at `v`. The cells that a token does not see do not exist for it, in the softmax and in the sum.
- `repeat_interleave` of the heads needs no line. The heads of `q` are taken apart into groups, and `k` and `v` have no `rep`: all of a group read the same one.
- If a mask is a buffer that a formula can make, write the formula, and leave the buffer out.

## Rotary positions

First see how the module pairs the cells of a head: halves (`x1, x2 = x.chunk(2, -1)`, then `cat((-x2, x1))`), or neighbours (`x[..., 0::2]` and `x[..., 1::2]`, or `view_as_complex`). `rotate_half(x, axis=r)` makes (-b, a) of (a, b).

```python
def by_halves(x):
    tok, hd = x.shape[-2:]
    freq = 1.0 / 10000 ** (torch.arange(0, hd, 2).float() / hd)
    angle = torch.outer(torch.arange(tok).float(), freq).repeat(1, 2)
    x1, x2 = x.chunk(2, dim=-1)
    return x * angle.cos() + torch.cat((-x2, x1), dim=-1) * angle.sin()

def neighbours(x):
    tok, hd = x.shape[-2:]
    freq = 1.0 / 10000 ** (torch.arange(0, hd, 2).float() / hd)
    angle = torch.outer(torch.arange(tok).float(), freq)
    y = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2)) * torch.polar(torch.ones_like(angle), angle)
    return torch.view_as_real(y).flatten(-2)

def from_start(x, pos):                      # the positions are given: a start, or a cache
    freq = 1.0 / 10000 ** (torch.arange(0, x.shape[-1], 2).float() / x.shape[-1])
    angle = torch.outer(pos.float(), freq).repeat(1, 2)
    x1, x2 = x.chunk(2, dim=-1)
    return x * angle.cos() + torch.cat((-x2, x1), dim=-1) * angle.sin()
```

```text
dim head:3, tok:4, hd:6, r:2, j:3

turned(x, angle):
  other = rotate_half(x, axis=hd)
  y = unflatten(x, hd -> r, j) * cos(angle) + unflatten(other, hd -> r, j) * sin(angle)
  return flatten(y, r, j -> hd)

by_halves(x : {head, tok, hd}):
  freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))
  return turned(x, outer(convert(position(tok), to=f32), freq))

neighbours(x : {head, tok, hd}):
  x = unflatten(x, hd -> j, r)
  freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))
  angle = outer(convert(position(tok), to=f32), freq)
  return flatten(x * cos(angle) + rotate_half(x, axis=r) * sin(angle), j, r -> hd)

from_start(x : {head, tok, hd}, pos : {tok} i32):
  freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))
  return turned(x, outer(convert(pos, to=f32), freq))
```

- For halves, write `rotate_half` with the whole axis `hd` and the angles without `hd`, as in `turned`. The values are the same with `axis=r`, or with `join(freq, freq, j, j -> hd)`, but `moonlet follow` does not recognise these in a run yet.
- 9.210340371976184 is the natural logarithm of 10000, the base (`theta`) here. Compute that of your module, and write all digits: with another base the values are only a little off.
- `position(tok)` counts from 0. If the module is given the positions, they are an input, as here. If it is given one number, the input has no axes: `start : {} i32`, and `pos = position(tok) + start`.

## Tables, caches, choosing

```python
def embedding(w, ids):                       # nn.Embedding, w[ids], index_select
    return F.embedding(ids, w)

def gather(x, i):                            # one row of numbers for each row of x
    return x.gather(-1, i)

def write(cache, slot, k):                   # cache[slot] = k, index_copy_, and reading up to there
    cache = cache.clone()
    cache[slot] = k
    seen = torch.arange(cache.shape[0])[None] <= slot[:, None]
    a = (k @ cache.T).masked_fill(~seen, -math.inf).softmax(-1)
    return a @ cache, cache

def best(x):
    v, i = x.topk(2, dim=-1)
    return v, i

def argmax(x):
    return x.argmax(-1)

def one_hot(ids):
    return F.one_hot(ids.long(), 6).float()

def scatter_add(x, ids):                     # row n of x is added to entry ids[n]
    return torch.zeros(6, x.shape[-1]).index_add_(0, ids.long(), x)

def scatter(x):                              # keep the best 2 in their places, and 0 elsewhere
    v, i = x.softmax(-1).topk(2, dim=-1)
    return torch.zeros_like(x).scatter(-1, i, v / v.sum(-1, keepdim=True))

def experts(x, score, w):                    # the loop of a mixture of experts, with nonzero or where
    v, i = score.softmax(-1).topk(2, dim=-1)
    out = torch.zeros_like(x)
    for e in range(w.shape[0]):
        row, col = torch.where(i == e)
        out.index_add_(0, row, F.silu(x[row] @ w[e].T) * v[row, col, None])
    return out

def flip(x):
    return x.flip(-1)
```

```text
dim tok:3, vocab:6, h:5, n:2, ctx:7, t:7, back:5, expert:4, o:5

embedding(w : {vocab, h}, ids : {tok} i32):
  return w[vocab=ids]

gather(x : {tok, h}, i : {tok, n} i32):
  return x[h=i]

write(cache : {ctx, h}, slot : {tok} i32, k : {tok, h}):
  cache = cache[ctx=slot <- k]
  seen = rename(cache, ctx -> t where t <= slot[tok])
  y = softmax(k *[h] seen, over=t) *[t] seen
  return y, cache

best(x : {tok, h}):
  v, i = topk(x, over=h, k=b:2)
  return v, i

argmax(x : {tok, h}):
  v, i = topk(x, over=h, k=one:1)
  return i[one=0]

one_hot(ids : {tok} i32):
  far = outer(ids, position(vocab) * 0 + 1) - position(vocab)
  return convert(1 - minimum(maximum(far, far * -1), 1), to=f32)

scatter_add(x : {tok, h}, ids : {tok} i32):
  return one_hot(ids) *[tok] x

scatter(x : {tok, h}):
  p = softmax(x, over=h)
  v, i = topk(p, over=h, k=b:2)
  return (p * 0)[h=i <- v / sum(v, over=b)]

experts(x : {tok, h}, score : {tok, expert}, w : {expert, o, h}):
  p = softmax(score, over=expert)
  v, i = topk(p, over=expert, k=b:2)
  share = (p * 0)[expert=i <- v]
  y = silu(x *[h] w)
  return sum(y * share, over=expert)

flip(x : {tok, h}):
  return x[h=position(back) * -1 + (size(h) - 1)]
```

- A cache that the module writes in place is an input and also a result, though `forward` does not return it: without it, nobody can make the next call. `check.py` compares it with the buffer after the call. Other axes that the cache and the new rows both have, such as `batch`, are paired.
- In `experts`, every expert computes every token, and those that were not chosen count 0. The values are the same, unless one that was not chosen is infinite or NaN, and the work is more: say so in the report. The loop picks tokens by their values, which a model cannot, but its result does not depend on that.
- The numbers in `x[h=i]` cannot have the axis `h`. If they do, as with `k[idx]` and an `idx` for each token, rename first: `k = rename(k, tok -> t)`, then `k[t=idx]`.
- `topk` takes the first of equal cells, and PyTorch may take another one.

## Masks from numbers

There are no comparisons and no `bool`. For whole numbers these formulas give 1 where it holds and 0 elsewhere:

```python
def at_least(a, b):
    return (a >= b).int()

def equal(a, b):
    return (a == b).int()

def choose(x, y, a, b):                      # torch.where, and masked_fill with a number
    return torch.where(a >= b, x, y)

def fill(x, a, b):                           # masked_fill with -inf
    return x.masked_fill(~(a >= b), -math.inf)

def lower(x):                                # tril
    return x.tril()
```

```text
dim n:4, m:4

at_least(a : {n} i32, b : {n} i32):
  return maximum(minimum(a - b + 1, 1), 0)

equal(a : {n} i32, b : {n} i32):
  return 1 - minimum(maximum(a - b, b - a), 1)

choose(x : {n}, y : {n}, a : {n} i32, b : {n} i32):
  on = convert(at_least(a, b), to=f32)
  return x * on + y * (1 - on)

fill(x : {n}, a : {n} i32, b : {n} i32):
  return x + log(convert(at_least(a, b), to=f32))

lower(x : {n, m}):
  row = outer(position(n), position(m) * 0 + 1)
  return x * convert(maximum(minimum(row - position(m) + 1, 1), 0), to=f32)
```

- `x * on` with an infinite or NaN `x` is NaN where `on` is 0. Then use `fill`.
- A `bool` argument of the module is an `i32` input with 1 and 0; `check.py` converts it.
- `x > 0` of numbers with a fraction has no formula that is right for every number. Often `maximum`, `minimum` or `amax` say what it is for. If not, see [what is not there](#what-is-not-there).

## Neighbours along an axis

There is no operation for a convolution or a running sum yet. These formulas compute the same: a table of the cells that each place reads, or a mask.

```python
def conv(x, w):                              # causal and depthwise: groups = channels, padded on the left
    y = F.pad(x.T[None], (w.shape[1] - 1, 0))
    return F.conv1d(y, w[:, None], groups=w.shape[0])[0].T

def conv_all(x, w):                          # every channel reads all channels, no padding
    return F.conv1d(x.T[None], w)[0].T

def cumsum(x):
    return x.cumsum(0)

def cummax(x):
    return x.cummax(0).values

def pool(x):                                 # avg_pool1d with a stride as long as its window
    return F.avg_pool1d(x.T[None], 2)[0].T
```

```text
dim tok:6, s:6, before:2, long:8, k:3, places:4, ch:5, out:7, g:3, c:2

conv(x : {tok, ch}, w : {ch, k}):
  none = outer(convert(position(before) * 0, to=f32), x[tok=0] * 0)
  padded = join(none, x, before, tok -> long)
  at = outer(position(tok), position(k) * 0 + 1) + position(k)
  return padded[long=at] *[k] w

conv_all(x : {tok, ch}, w : {out, ch, k}):
  at = outer(position(places), position(k) * 0 + 1) + position(k)
  return x[tok=at] *[k, ch] w

cumsum(x : {tok, ch}):
  row = outer(position(tok), position(s) * 0 + 1)
  seen = convert(maximum(minimum(row - position(s) + 1, 1), 0), to=f32)
  return seen *[s] rename(x, tok -> s)

cummax(x : {tok, ch}):
  x = rename(x, tok -> s)
  row = outer(position(tok), position(s) * 0 + 1)
  seen = convert(maximum(minimum(row - position(s) + 1, 1), 0), to=f32)
  return amax(outer(log(seen), x * 0 + 1) + x, over=s)

pool(x : {tok, ch}):
  return sum(unflatten(x, tok -> g, c), over=c) / size(c)
```

- The weight of a depthwise `nn.Conv1d` is {channels, 1, kernel}. Take the 1 as an axis of its own, and read `w[one=0]`.
- PyTorch's convolution does not turn the kernel round. Neither do these.
- `cumsum` and `cummax` here compute every pair of places: right, but slow for a long axis. Say so in the report.
- Other strides and dilations change only `at`: `position(places) * stride`, `position(k) * dilation`.

## Layers and tokens one after the other

A loop over layers or tokens is a function for one round, and `repeat`:

```python
def layers(x, w):                            # for layer in self.layers: x = layer(x)
    for n in range(len(w)):
        x = x + F.silu(x @ w[n].T)
    return x

def recurrence(state, x, g):                 # a state that goes on, and an output for each token
    out = []
    for n in range(len(x)):
        state = state * g[n] + x[n]
        out.append(state * 3)
    return torch.stack(out), state
```

```text
dim layer:3, tok:4, h:5, o:5

block(x, w):
  return x + rename(silu(x *[h] w), o -> h)

layers(x : {tok, h}, w : {layer, o, h}):
  return repeat block over layer (x, w)

step(state, x, g):
  state = state * g + x
  return state, state * 3

recurrence(state : {h}, x : {tok, h}, g : {tok}):
  last, all = repeat step over tok (state ; x, g)
  return all, last
```

- `repeat f over layer (x, p.layers)` calls `f` once for each entry, and hands on the first argument. `repeat f over layer[0..2] (x, p)` takes layers 0, 1 **and 2**. For two values that go on: `x, y = repeat f over layer (x, y ; p)`.
- What `f` returns beyond that comes back with the axis in front, as `all` does. An argument that does not have the axis goes whole to every round.
- Layers of different kinds are separate calls, each with weights of its own.
- If a state begins as 0, a mistake may not show in the first round. Give it random numbers in the comparison.

## What is not there

| PyTorch | What to do |
|---|---|
| random numbers: `rand_like`, `multinomial`, `bernoulli`, dropout in training | Stop. If the caller can make them, ask whether they may be an input. Dropout in `eval()` is left out |
| a loop or an `if` that depends on the values of a tensor; shapes from data (`nonzero`, `x[mask]`, `unique`) | Stop, unless the result does not depend on it, as with [`experts`](#tables-caches-choosing) |
| `erf`, `gelu` without `approximate="tanh"`, `sort`, `x > 0` where it matters, `linalg.*`, `fft`, whole numbers divided (`//`, `%`) | An `op` line, below |
| gradients, losses, optimizers | Not part of a model |
| `scaled_dot_product_attention(…, dropout_p=…)`, `need_weights`, `past_key_values=None`, and other branches | Only the branch that runs. Write down which |

An operation of your own gets a line that says its axes and not what it computes:

```text
op erf x{*} -> {*}

gelu(x : {t:5, h:6}):
  return x * (erf(x / sqrt(2)) + 1) * 0.5
```

`moonlet compile` accepts it, and `moonlet run` needs a device program that computes it (`docs/extending.md` in the repository of Moonlet). Without one, `check.py` ends with "not compared". Then the report says that the values of this file are **not checked**: nothing in it says what the operation computes, but its name.

The rest of the file can still be compared. In a copy, put the same stand-in on both sides, such as `gelu_tanh` in the model and `nn.GELU(approximate="tanh")` in the module. Hand in the file with the `op` line, and say that this is how it was compared.
