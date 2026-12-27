# Attention with a memory of fixed size

Attention usually keeps the keys and values of all tokens, and every new token compares itself with each of them. Some models keep one matrix `S` for each head instead, which every token changes a little. It does not grow. This example computes one token of such a layer on two chips, with two placements: they give the same values, and one sends almost three times as much as the other.

You need `moonlet` ([install](../../docs/install.md)), and Python with NumPy to check the numbers. The commands start in the folder of the repository.

## The model

```console
$ cat examples/linear-attention/attention.logical.moonlet
# Attention with a memory of fixed size, for one token. S is the memory: it fades, the key and value of the token are written into
# it, and the query reads it.
dim hidden:8, head:4, key:3, val:2

params Weights:
  q, k : {hidden, head, key}
  v    : {hidden, head, val}
  fade : {hidden, head}
  out  : {head, val, hidden}

attention(x : {hidden}, S : {head, key, val}, p : Weights):
  q = x *[hidden] p.q
  k = x *[hidden] p.k
  v = x *[hidden] p.v
  fade = x *[hidden] p.fade
  unit = k / sqrt(sum(k * k, over=key) + 1e-6)
  S = S * exp(maximum(fade, 0) * -1)
  # what S already says about this key is not written again
  S = S + outer(unit, v - S *[key] unit)
  y = (S *[key] q) *[head, val] p.out
  return y, S
```

`S` comes in and goes out, so the result of one token is the input of the next.

## Two placements

The first divides everything by heads, also the memory. `chip: S.new.head` says that each chip keeps its half of the new `S` ([more](../../docs/placements/divided-results.md)):

```console
$ cat examples/linear-attention/heads.place.moonlet
# each chip has half of the heads, and keeps its half of S for the next token
place attention on G:
  chip: head
  chip: S.new.head
$ moonlet compile examples/linear-attention --place heads -o heads.system.moonlet
examples/linear-attention: model attention, topology two-chips, placement heads
$ moonlet show heads.system.moonlet
heads.system.moonlet: 2 devices, all do the same

         devices 0 1
load     7 values, 784
compute  19: matmul ×7, mul ×3, sum, offset, sqrt, div, clamp_min, scale, exp,
           sub, add
ar1      all_reduce y  hidden:8, 32  among 0 1
return   y, S.new

in all   nvswitch ×1, gives 32, makes 32
held     808, at m1
```

The second divides only the products with the weights. This is what comes out if each linear layer is divided by itself and has to give back a whole tensor: the lines between them are computed on both chips, with all of `S`.

```console
$ cat examples/linear-attention/gathered.place.moonlet
# only the products with the weights are divided: q, k, v and fade are gathered, and each chip keeps all of S
place attention on G:
  chip: p.q.head, p.k.head, p.v.head, p.fade.head, p.out.hidden
  q, k, v, fade → whole
$ moonlet compile examples/linear-attention --place gathered -o gathered.system.moonlet
examples/linear-attention: model attention, topology two-chips, placement gathered
$ moonlet show gathered.system.moonlet
gathered.system.moonlet: 2 devices, all do the same

         devices 0 1
load     7 values, 832
compute  1: matmul
ag1      all_gather q.whole1  head:4 key:3, gives 24, holds 48  among 0 1
compute  1: matmul
ag2      all_gather k.whole1  head:4 key:3, gives 24, holds 48  among 0 1
compute  1: matmul
ag3      all_gather v.whole1  head:4 val:2, gives 16, holds 32  among 0 1
compute  1: matmul
ag4      all_gather fade.whole1  head:4, gives 8, holds 16  among 0 1
compute  15: mul ×3, sum, offset, sqrt, div, clamp_min, scale, exp, matmul ×3,
           sub, add
ag5      all_gather y  hidden:8, gives 16, holds 32  among 0 1
return   y, S.new

in all   nvswitch ×5, gives 88, makes 176
held     856, at m1
```

## What each chip sends for a token

| Placement | What | Bytes each chip gives | Of `S` on each chip |
|---|---|---|---|
| `heads` | the partial sums of `y` | 32 | half |
| `gathered` | its halves of `q`, `k`, `v`, `fade` and `y` | 88 | all |

- **Why:** a head needs nothing from another head until the last product, which sums over them. So dividing by heads leaves one communication.
- **It depends on the sizes.** `heads` sends `hidden` numbers. `gathered` sends half of `hidden` and half of each head, which has 2 × `key` + `val` + 1 numbers. With few or small heads and a large `hidden`, that can be less.
- **The compiler does not choose.** It does what the placement says, and `moonlet show` says what that costs.

## Two tokens

`S` begins with zeros. After the first token, `S.new.npy` is the `S` of the second:

```console
$ moonlet split heads.system.moonlet -o parts
parts: devices.txt p0.prog system.moonlet
$ cp -r examples/linear-attention/inputs in
$ moonlet run parts --inputs in --results first
2 devices, one process each: 1799288 1799290
y : {hidden:8} f32 ^ → first/y.npy
S.new : {head:4/chip, key:3, val:2} f32 → first/S.new.npy
$ cp first/S.new.npy in/S.npy && cp examples/linear-attention/second/x.npy in/x.npy
$ moonlet run parts --inputs in --results second
2 devices, one process each: 1799295 1799297
y : {hidden:8} f32 ^ → second/y.npy
S.new : {head:4/chip, key:3, val:2} f32 → second/S.new.npy
```

The same with NumPy:

```console
$ python3 -c "
> import numpy as np
> folder = 'examples/linear-attention/'
> w = {n: np.load(f'{folder}inputs/p_{n}.npy') for n in ['q', 'k', 'v', 'fade', 'out']}
> S = np.zeros((4, 3, 2))
> for x in np.load(folder + 'inputs/x.npy'), np.load(folder + 'second/x.npy'):
>     q, k, v, fade = (np.tensordot(x, w[n], 1) for n in ['q', 'k', 'v', 'fade'])
>     k = k / np.sqrt((k * k).sum(1, keepdims=True) + 1e-6)
>     S = S * np.exp(-np.maximum(fade, 0))[:, None, None]
>     S = S + np.einsum('hk,hv->hkv', k, v - np.einsum('hkv,hk->hv', S, k))
> y = np.einsum('hkv,hk,hvo->o', S, q, w['out'])
> print(np.allclose(y, np.load('second/y.npy'), atol=1e-5), np.allclose(S, np.load('second/S.new.npy'), atol=1e-5))"
True True
```

The other placement gives the same for the second token, whose `S` is no longer zero:

```console
$ moonlet same heads.system.moonlet gathered.system.moonlet --inputs in
y: looks equal
  largest difference 2.384185791015625e-7 at y[hidden 6]: reference 3.0746374130249023, changed 3.0746376514434814; allowed 0.00046761584405880744
S.new: looks equal
  largest difference 0.0 at S.new[head 0, key 0, val 0]: reference 2.586172342300415, changed 2.586172342300415; allowed 0.0001136438844972458, all bits are equal
together: looks equal, furthest off: 2.384185791015625e-7 at y[hidden 6]; allowed 0.00046761584405880744
```

The files between the tokens are only for looking at. A program that runs once for every token [leaves `S` on the chips](../../docs/running/tokens.md).
