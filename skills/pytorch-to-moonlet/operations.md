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
- **Element types** stand after the shape: `ids : {tok} i32`, `p : Mlp bf16`. Without one it is `f32`. For a module in `bf16`, write `bf16` at every input and every group of weights; in Python, `Model(…, default_dtype=bf16)` does that. Nothing is converted by itself: `convert(x, to=f32)`.
- **`*[…]` next to `*`, `/`, `+` or `-`** can need parentheses: `(q *[hd] k) / 2`.
- **Numbers** are `0.5`, `1e-6`, `inf`, `size(hd)`, `sqrt(size(hd))` and what `* / + -` make of them. Not the logarithm: write the number.
- **Several results** each need a name: `return y, cache`, and not `return y * 2, cache`. An input can be a result too.
- **A result has its axes in some order**, that of the operation that made it, and `moonlet run` writes the cells so. `a *[s] b` and `outer(a, b)` have first what is left of `a`, then that of `b`, and `x[h=i]` has first the axes of `i`. `check.py` says it if the module has another order. Then write that of the module into the head of the function that is placed: `f(x : {b, tok}) -> {tok, b}:`. It must have all axes. The cells are moved at the end, without communication. A head of a function that is called does not do this.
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

copies(x : {b, in}) -> {b, copy, in}:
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

There are `silu`, `exp`, `log`, `erf`, `sqrt`, `cos`, `sin`, `maximum` and `minimum`. The rest are formulas of these. They hold for large cells too: `exp(x) / (exp(x) + 1)` would be infinite divided by infinite. Some call others from the same block: copy those too.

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

def gelu(x):                                 # the exact one, if nothing else is said
    return F.gelu(x)

def gelu_tanh(x):                            # approximate="tanh"
    return F.gelu(x, approximate="tanh")
```

```text
dim t:5, h:6

sigmoid(x : {t, h}):
  return 1 / (exp(x * -1) + 1)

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
  return 1 / (abs_(x) + 1)

rsqrt(x : {t, h}):
  return 1 / sqrt(x * x + 1e-6)

gelu(x : {t, h}):
  return x * (erf(x * 0.7071067811865476) + 1) * 0.5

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

First see how the module pairs the cells of a head: halves (`x1, x2 = x.chunk(2, -1)`, then `cat((-x2, x1))`), or neighbours (`x[..., 0::2]` and `x[..., 1::2]`, or `view_as_complex`). `rotate_half(x, over=r)` makes (-b, a) of (a, b).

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

by_halves(x : {head, tok, hd}):
  x = unflatten(x, hd -> r, j)
  freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))
  angle = outer(convert(position(tok), to=f32), freq)
  return flatten(x * cos(angle) + rotate_half(x, over=r) * sin(angle), r, j -> hd)

neighbours(x : {head, tok, hd}):
  x = unflatten(x, hd -> j, r)
  freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))
  angle = outer(convert(position(tok), to=f32), freq)
  return flatten(x * cos(angle) + rotate_half(x, over=r) * sin(angle), j, r -> hd)

from_start(x : {head, tok, hd}, pos : {tok} i32):
  x = unflatten(x, hd -> r, j)
  freq = exp(convert(position(j), to=f32) * (-9.210340371976184 / size(j)))
  angle = outer(convert(pos, to=f32), freq)
  return flatten(x * cos(angle) + rotate_half(x, over=r) * sin(angle), r, j -> hd)
```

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

flip(x : {tok, h}) -> {tok, back}:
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

`window(x, tok -> tok, k:4, before=3)` gives each `tok` itself and the 3 entries before it, along a new axis `k`. What a convolution, a pooling or an attention does with them is an ordinary product, sum, `amax` or `softmax`.

```python
def causal_conv(x, w):                        # nn.Conv1d with groups = channels, padded on the left
    y = F.pad(x.transpose(1, 2), (w.shape[-1] - 1, 0))
    return F.conv1d(y, w, groups=w.shape[0]).transpose(1, 2)

def cut_off(x, w):                           # padding on both sides, and the end is thrown away: causal too
    p = (w.shape[-1] - 1) * 2
    return F.conv1d(x, w, padding=p, dilation=2, groups=w.shape[0])[..., :-p]

def conv1d(x, w, b):
    return F.conv1d(x, w, b, stride=2, padding=1)

def conv2d(x, w):
    return F.conv2d(x, w, padding=1)

def conv_groups(x, w):                       # each half of the channels has filters of its own
    return F.conv2d(x, w, stride=2, padding=1, groups=2)

def patches(x, w):                           # a stride as long as the kernel: windows that do not overlap
    return F.conv2d(x, w, stride=2).flatten(2).transpose(1, 2)

def max_pool(x):
    return F.max_pool2d(x, 3, stride=2, padding=1)

def avg_pool(x):                             # it divides by 3 at the ends too (count_include_pad)
    return F.avg_pool1d(x, 3, stride=1, padding=1)

def cumsum(x):
    return x.cumsum(0)

def cummax(x):
    return x.cummax(0).values
```

```text
dim n:2, tok:9, s:9, ch:6, one:1, k:4, in:3, out:5, j:3
dim row:8, col:10, a:3, b:3, g:2, half:3, few:4, each:2, y:4, x:5, c:2, d:2

causal_conv(x : {n, tok, ch}, w : {ch, one, k}):
  return sum(window(x, tok -> tok, k, before=3) * w[one=0], over=k)

cut_off(x : {n, ch, tok}, w : {ch, one, k}):
  return sum(window(x, tok -> tok, k, dilation=2, before=6) * w[one=0], over=k)

conv1d(x : {n, in, tok}, w : {out, in, j}, b : {out}) -> {n, out, t2}:
  return w *[in, j] window(x, tok -> t2, j, stride=2, before=1, after=1) + b

conv2d(x : {n, in, row, col}, w : {out, in, a, b}) -> {n, out, row, col}:
  return w *[in, a, b] window(window(x, row -> row, a, before=1, after=1), col -> col, b, before=1, after=1)

conv_groups(x : {n, ch, row, col}, w : {few, half, a, b}) -> {n, filters, r2, c2}:
  x = window(window(x, row -> r2, a, stride=2, before=1, after=1), col -> c2, b, stride=2, before=1, after=1)
  y = unflatten(w, few -> g, each) *[half, a, b] unflatten(x, ch -> g, half)
  return flatten(y, g, each -> filters)

patches(x : {n, in, row, col}, w : {out, in, c, d}):
  p = unflatten(unflatten(x, row -> y, c), col -> x, d) *[in, c, d] w
  return flatten(p, y, x -> places)

max_pool(x : {n, in, row, col}):
  y = amax(window(x, row -> r2, a, stride=2, before=1, after=1), over=a)
  return amax(window(y, col -> c2, b, stride=2, before=1, after=1), over=b)

avg_pool(x : {n, ch, tok}):
  return sum(window(x, tok -> tok, j, before=1, after=1), over=j) / size(j)

cumsum(x : {tok, ch}):
  row = outer(position(tok), position(s) * 0 + 1)
  seen = convert(maximum(minimum(row - position(s) + 1, 1), 0), to=f32)
  return seen *[s] rename(x, tok -> s)

cummax(x : {tok, ch}):
  x = rename(x, tok -> s)
  row = outer(position(tok), position(s) * 0 + 1)
  seen = convert(maximum(minimum(row - position(s) + 1, 1), 0), to=f32)
  return amax(outer(log(seen), x * 0 + 1) + x, over=s)
```

- **`padding=p`** is `before=p, after=p`, and `F.pad(x, (l, r))` is `before=l, after=r`. Look at which side is padded: `before=3` and `after=3` have the same shape, and only one is causal. Entries that do not exist count 0 in a sum, and `amax` skips them, as `max_pool2d` does. Another padding (`mode="reflect"`, a number that is not 0) is a `join` before the window.
- **`stride` and `dilation`** are those of PyTorch. The number of windows is computed: give the new axis no size, or the one that you expect, which is then checked. `tok -> tok` keeps the name, and needs as many windows as entries.
- **The kernel is not turned round**, neither in PyTorch nor here.
- **The order of the axes.** The two new axes stand where the old one was, so a depthwise convolution and a pooling have the order of PyTorch. `w *[in, a, b] window(…)` has first what is left of `w`: {out, row, col} for one image, as PyTorch, and {out, n, row, col} for several. The head puts `n` first: `-> {n, out, row, col}`. In a model of several functions only the one that is placed needs that, because no other step depends on the order.
- **The weight** is {out, in / groups, kernel}. That of a depthwise `nn.Conv1d` has a 1 there, which gets an axis of its own: `w[one=0]`.
- **Attention to the last 4 tokens** is `softmax(q *[hd] window(k, tok -> tok, t:4, before=3), over=t) *[t] window(v, tok -> tok, t:4, before=3)`.
- **Memory:** a window of 3 × 3 is 9 times as large as its value. For a stride as long as the kernel, use `unflatten`, as in `patches`: it copies nothing twice.
- `cumsum` and `cummax` here compute every pair of places: right, but slow for a long axis. Say so in the report.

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
| the values of `torch.sort` | `sort(x, over=h)`, the smallest first, with the `op` line `op sort x{*, over} -> {*, over} whole over`. With `descending=True`: `-1 * sort(-1 * x, over=h)`, which still has NaN last, and PyTorch has it first. The indices need an `op` line of their own, and for all of these see below |
| `round`, `x > 0` where it matters, `linalg.*`, `fft`, whole numbers divided (`//`, `%`) | An `op` line, below |
| gradients, losses, optimizers | Not part of a model |
| `scaled_dot_product_attention(…, dropout_p=…)`, `need_weights`, `past_key_values=None`, and other branches | Only the branch that runs. Write down which |

An operation of your own gets a line that says its axes and not what it computes:

```text
op round x{*} -> {*}

steps(x : {t:5, h:6}):
  return round(x / 0.25) * 0.25
```

`moonlet compile` accepts it, and `moonlet run` needs a device program that computes it (`docs/extending.md` in the repository of Moonlet). Without one, `check.py` ends with "not compared". Then the report says that the values of this file are **not checked**: nothing in it says what the operation computes, but its name.

The rest of the file can still be compared. In a copy, put the same stand-in on both sides, such as `sin` in the model and `torch.sin` in the module. Hand in the file with the `op` line, and say that this is how it was compared.
