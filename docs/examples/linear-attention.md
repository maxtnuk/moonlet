# Linear attention

This layer keeps one matrix `S` for each head instead of all keys and values, and every token changes it a little. There are two natural ways to divide it over two chips. One sends almost three times as much as the other.

**By heads.** Each chip has half of the heads, and its half of `S`:

```console
$ cat examples/linear-attention/heads.place.moonlet
# each chip has half of the heads, and keeps its half of S for the next token
place attention on G:
  chip: head
  chip: S.new.head
$ moonlet compile examples/linear-attention --place heads -o heads.system.moonlet
examples/linear-attention: model attention, topology two-chips, placement heads
$ moonlet show heads.system.moonlet | grep -E 'all_|in all'
ar1      all_reduce y  hidden:8, 32  among 0 1
in all   nvswitch ×1, gives 32, makes 32
```

**Layer by layer.** Only the products with the weights are divided, and each gives back a whole value. This is what comes out if every linear layer is divided by itself:

```console
$ cat examples/linear-attention/gathered.place.moonlet
# only the products with the weights are divided: q, k, v and fade are gathered, and each chip keeps all of S
place attention on G:
  chip: p.q.head, p.k.head, p.v.head, p.fade.head, p.out.hidden
  q, k, v, fade → whole
$ moonlet compile examples/linear-attention --place gathered -o gathered.system.moonlet
examples/linear-attention: model attention, topology two-chips, placement gathered
$ moonlet show gathered.system.moonlet | grep -E 'all_|in all'
ag1      all_gather q.whole1  head:4 key:3, gives 24, holds 48  among 0 1
ag2      all_gather k.whole1  head:4 key:3, gives 24, holds 48  among 0 1
ag3      all_gather v.whole1  head:4 val:2, gives 16, holds 32  among 0 1
ag4      all_gather fade.whole1  head:4, gives 8, holds 16  among 0 1
ag5      all_gather y  hidden:8, gives 16, holds 32  among 0 1
in all   nvswitch ×5, gives 88, makes 176
```

Both on one page:

```console
$ moonlet show heads.system.moonlet gathered.system.moonlet --html linear.html
linear.html: open it in a browser
```

<!-- page: linear.html at step 5 -->

- **step 5**: `chip:e1` reads `k`, half of the heads, in the first plan. In the second one, each chip has `k.whole1`, all four heads, and computes the same as the other one.
- **step 17**: `chip:e12` makes `S.new`. Each chip keeps half of it in the first plan, and all in the second one.
- **step 20**: the last sum, `nvswitch:ar1`, is all that the first plan sends.

Both give the same values:

```console
$ moonlet same heads.system.moonlet gathered.system.moonlet --random 1 | grep ^seed
seed 1: y: looks equal
seed 1: S.new: looks equal
```

- **Why:** a head needs nothing from another head until the last product, which sums over them. So dividing by heads leaves one communication.
- **It depends on the sizes.** With few or small heads and a large `hidden`, gathering can be less.
- **The compiler does not choose.** It does what the placement says, and `moonlet show` says what that costs.

The [README of the example](../../examples/linear-attention/README.md) has the whole model, runs it for two tokens, and compares with NumPy.
