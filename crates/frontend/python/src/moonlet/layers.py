# pyright: reportGeneralTypeIssues=false
"""Layers to use as they are, or to copy and change. Give them your own axes; the names here do not matter."""

from . import _new_python  # noqa: F401
from .ops import dot, rename, rmsnorm, rotate_half, silu, softmax
from .weights import Params


class Attention[hidden, kv, g, hd](Params):
    """`kv` groups of heads share their keys and values; `g` heads are in each, with `hd` numbers per head."""

    q: {hidden, kv, g, hd}
    k: {hidden, kv, hd}
    v: {hidden, kv, hd}
    o: {kv, g, hd, hidden}


class Mlp[hidden, ffn](Params):
    gate: {hidden, ffn}
    up: {hidden, ffn}
    down: {ffn, hidden}


class Block[hidden, kv, g, hd, ffn](Params):
    norm1: {hidden}
    norm2: {hidden}
    attn: Attention[hidden, kv, g, hd]
    mlp: Mlp[hidden, ffn]


def norm[hidden](x: {hidden, ...}, w: {hidden}, *, eps: float = 1e-5) -> {hidden, ...}:
    """Root mean square normalization with a weight. `eps` is added to the mean of the squares."""
    return rmsnorm(x, over=hidden, eps=eps) * w


def rope[tok, hd](x: {tok, hd, ...}, cos: {tok, hd}, sin: {tok, hd}) -> {tok, hd, ...}:
    """Turns pairs of numbers by an angle that depends on the position."""
    return x * cos + rotate_half(x, over=hd) * sin


def attention[tok, hidden, kv, g, hd, t](
    x: {tok, hidden}, p: Attention[hidden, kv, g, hd], cos: {tok, hd}, sin: {tok, hd}, *, causal: bool, scale: float
) -> {tok, hidden}:
    """With `causal`, a token sees only itself and those before it. `scale` is the factor of the scores, mostly `hd**-0.5`."""
    q = rope(dot(x, p.q, over=hidden), cos, sin)
    k = rope(dot(x, p.k, over=hidden), cos, sin)
    v = dot(x, p.v, over=hidden)
    scores = dot(q, rename(k, tok, to=t, until=tok if causal else None), over=hd) * scale
    probs = softmax(scores, over=t)
    return dot(dot(probs, rename(v, tok, to=t, until=tok if causal else None), over=t), p.o, over=(kv, g, hd))


def mlp[hidden, ffn](x: {hidden, ...}, p: Mlp[hidden, ffn]) -> {hidden, ...}:
    return dot(silu(dot(x, p.gate, over=hidden)) * dot(x, p.up, over=hidden), p.down, over=ffn)


def block[tok, hidden, kv, g, hd, ffn](
    x: {tok, hidden}, p: Block[hidden, kv, g, hd, ffn], cos: {tok, hd}, sin: {tok, hd}, *, causal: bool, scale: float, eps: float = 1e-5
) -> {tok, hidden}:
    """`eps` is that of both norms, and the other settings are those of `attention`."""
    x = x + attention(norm(x, p.norm1, eps=eps), p.attn, cos, sin, causal=causal, scale=scale)
    return x + mlp(norm(x, p.norm2, eps=eps), p.mlp)


__all__ = ["Attention", "Block", "Mlp", "attention", "block", "mlp", "norm", "rope"]
