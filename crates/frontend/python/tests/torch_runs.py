"""Small programs for `torch.distributed`, right ones and ones with a mistake, on gloo with random cells.

    python tests/torch_runs.py <file> [<part of a name>]

writes the recordings of all of them to a file, which the tests of the crate moonlet-follow read, so that those need no PyTorch. Every one says
whether the values of the run were right, which moonlet-follow does not get to know.
"""

import datetime
import functools
import math
import os
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Placement, Replicate, Shard, distribute_tensor
from torch.utils._python_dispatch import _disable_current_modes

from moonlet.torch import Recorder

type Program = Callable[[Recorder, int], tuple[torch.Tensor, torch.Tensor]]
"""Gives what it computed, and what is right."""

LIMIT = datetime.timedelta(seconds=6)
CASES: dict[str, tuple[str, int, Program]] = {}
"""Name: the system, the number of ranks, and the program."""


def case(name: str, system: str, program: Callable[..., tuple[torch.Tensor, torch.Tensor]], ranks: int = 2, **given: object) -> None:
    CASES[name] = (system, ranks, functools.partial(program, **given))


def unseen[**P, T](f: Callable[P, T]) -> Callable[P, T]:
    """Keeps what `f` does out of the recording, which is about the program and not about where its inputs come from."""

    @functools.wraps(f)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        with _disable_current_modes():
            return f(*args, **kwargs)

    return call


@unseen
def rand(seed: int, *shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(*shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


f64 = functools.partial(rand, dtype=torch.float64)


@unseen
def piece(t: torch.Tensor, dim: int, k: int, n: int) -> tuple[torch.Tensor, list[int]]:
    size = t.shape[dim] // n
    start = [0] * t.dim()
    start[dim] = k * size
    return t.narrow(dim, k * size, size).clone(), start


def gather(t: torch.Tensor, dim: int, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    out = [torch.empty_like(t) for _ in range(2)]
    dist.all_gather(out, t, group=group)
    return torch.cat(out, dim)


# x·W over two devices


def product(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    right = x @ w
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, 0 if how == "same piece" else k, 2)
    if how == "f64":
        a, b = a.double(), b.double()
    rec.input("x", a, sa)
    rec.input("w", b, None if how == "no start" else sb)
    if how == "other cells":
        b.data = b.flip(0)
    with torch.inference_mode(how == "inference mode"):
        y = F.linear(a, b.t()) if how in ("linear", "inference mode") else torch.einsum("th,hf->tf", a, b) if how == "einsum" else a @ b
    match how:
        case "function":
            y = y.exp().log()
            dist.all_reduce(y)
        case "alias":
            y[0] = 0
            dist.all_reduce(y)
        case "functional":
            y = fc.all_reduce(y, "sum", dist.group.WORLD)
        case "functional no wait":
            y = torch.ops._c10d_functional.all_reduce(y, "sum", "0")
        case "async and wait":
            work = dist.all_reduce(y, async_op=True)
            work.wait()
        case "async no wait":
            dist.all_reduce(y, async_op=True)
        case "async, used before wait":
            work = dist.all_reduce(y, async_op=True)
            z = y.t().contiguous()
            work.wait()
            y = z.t()
        case "async, asked in a loop":
            work = dist.all_reduce(y, async_op=True)
            while not work.is_completed():
                pass
        case "written by NumPy":
            cells = y.numpy()
            y.copy_(y.clone())
            cells[0] = 0
            dist.all_reduce(y)
        case "send and receive":
            other = torch.empty_like(y)
            works = [dist.isend(y, 1), dist.irecv(other, 1)] if k == 0 else [dist.irecv(other, 0), dist.isend(y, 0)]
            [w.wait() for w in works]
            y = y + other
        case "one rank skips":
            if k == 0:
                dist.all_reduce(y)
        case "no reduce":
            pass
        case "max":
            dist.all_reduce(y, op=dist.ReduceOp.MAX)
        case "twice":
            dist.all_reduce(y)
            dist.all_reduce(y)
        case _:
            dist.all_reduce(y)
    rec.result(y)
    return y, right


for how in [
    "right",
    "linear",
    "einsum",
    "functional",
    "async and wait",
    "no start",
    "same piece",
    "f64",
    "function",
    "alias",
    "async no wait",
]:
    case(f"product/{how}", "product", product, how=how)
for how in ["inference mode", "written by NumPy", "other cells", "send and receive"]:
    case(f"product/{how}", "product", product, how=how)
for how in ["async, used before wait", "async, asked in a loop", "functional no wait", "one rank skips", "no reduce", "max", "twice"]:
    case(f"product/{how}", "product", product, how=how)


# a small MLP, cut along ffn or along hidden


def cut_ffn(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, up, down = rand(1, 8, 4), rand(2, 4, 16), rand(3, 16, 4)
    right = F.silu(x @ up) @ down
    (u, su), (d, sd) = piece(up, 1, k, 2), piece(down, 0, k, 2)
    rec.input("x", x, [0, 0])
    rec.input("up", u, su)
    rec.input("down", d, sd)
    wide = x @ u
    if how != "no `silu`":
        wide = F.silu(wide)
    y = wide @ (u.t() if how == "up for down" else d)
    dist.all_reduce(y)
    rec.result(y)
    return y, right


def cut_hidden(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, up, down = rand(1, 8, 4), rand(2, 4, 16), rand(3, 16, 4)
    right = F.silu(x @ up) @ down
    (a, sa), (u, su), (d, sd) = piece(x, 1, k, 2), piece(up, 0, k, 2), piece(down, 1, k, 2)
    rec.input("x", a, sa)
    rec.input("up", u, su)
    rec.input("down", d, sd)
    wide = a @ u
    if how == "silu before sum":
        wide = F.silu(wide)
        dist.all_reduce(wide)
    else:
        dist.all_reduce(wide)
        wide = F.silu(wide)
    y = wide @ d
    match how:
        case "joined backwards":
            out = [torch.empty_like(y) for _ in range(2)]
            dist.all_gather(out, y)
            y = torch.cat(out[::-1], 1)
        case "joined along tok":
            whole = torch.empty(16, 2)
            dist.all_gather_into_tensor(whole, y)
            y = whole.view(8, 4)
        case "into tensor":
            whole = torch.empty(4, 8)
            dist.all_gather_into_tensor(whole, y.t().contiguous())
            y = whole.t()
        case _:
            y = gather(y, 1)
    rec.result(y)
    return y, right


for how in ["right", "no `silu`", "up for down"]:
    case(f"ffn cut along ffn/{how}", "cut-ffn", cut_ffn, how=how)
for how in ["right", "into tensor", "silu before sum", "joined backwards", "joined along tok"]:
    case(f"ffn cut along hidden/{how}", "cut-hidden", cut_hidden, how=how)


def on_four(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """tok over two boards, and ffn over the two cores of each."""
    x, up, down = rand(1, 8, 4), rand(2, 4, 16), rand(3, 16, 4)
    right = F.silu(x @ up) @ down
    board, core = divmod(k, 2)
    boards = [dist.new_group(ranks, timeout=LIMIT) for ranks in ([0, 1], [2, 3])]
    cables = [dist.new_group(ranks, timeout=LIMIT) for ranks in ([0, 2], [1, 3])]
    (a, sa), (u, su), (d, sd) = piece(x, 0, board, 2), piece(up, 1, core, 2), piece(down, 0, core, 2)
    rec.input("x", a, sa)
    rec.input("up", u, su)
    rec.input("down", d, sd)
    y = F.silu(a @ u) @ d
    dist.all_reduce(y, group=cables[core] if how == "other group" else None if how == "all ranks" else boards[board])
    y = gather(y, 0, group=cables[core])
    rec.result(y)
    return y, right


for how in ["right", "other group", "all ranks"]:
    case(f"ffn on four/{how}", "on-four", on_four, ranks=4, how=how)


# softmax and a product, over the axis that is cut and over the other one


def normed(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6, 4)
    right = torch.softmax(x, 1) @ w * x[:, :4]
    b, sb = piece(w, 1, k, 2)
    c, sc = piece(x[:, :4], 1, k, 2)
    rec.input("x", x, [0, 0])
    rec.input("w", b, sb)
    rec.input("c", c, sc)
    if how == "by hand":
        e = x.exp()
        p = e / e.sum(1, keepdim=True)
    else:
        p = torch.softmax(x, 0 if how == "over the other axis" else 1)
    y = p @ b * c
    y = gather(y, 1)
    rec.result(y)
    return y, right


for how in ["right", "by hand", "over the other axis"]:
    case(f"softmax/{how}", "softmax", normed, how=how)


# an rmsnorm, which PyTorch computes in several steps. The eps is large, so that a mistake with it shows in the values


def rms(x: torch.Tensor, how: str) -> torch.Tensor:
    match how:
        case "function":
            return F.rms_norm(x, (6,), eps=0.1)
        case "root and division":
            return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 0.1)
        case "power":
            return (0.1 + x.pow(2).mean(dim=1, keepdim=True)) ** -0.5 * x
        case "eps outside the root":
            return x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 0.1)
        case "eps outside the inverse root":
            return x * (torch.rsqrt(x.pow(2).mean(-1, keepdim=True)) + 0.1)
        case "another eps":
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 0.01)
        case "no eps":
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))
        case "eps twice":
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 0.1 + 0.1)
        case "sum":
            return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 0.1)
        case "mean over tok":
            return x * torch.rsqrt(x.pow(2).mean(0, keepdim=True) + 0.1)
        case "mean over both":
            return x * torch.rsqrt(x.pow(2).mean((0, 1), keepdim=True) + 0.1)
        case "mean of halves":
            return torch.cat([rms(half, "") for half in x.chunk(2, 1)], 1)
        case "no root":
            return x / (x.pow(2).mean(-1, keepdim=True) + 0.1)
        case "multiplied by the root":
            return x * torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 0.1)
        case "cubes":
            return x * torch.rsqrt(x.pow(3).mean(-1, keepdim=True).abs() + 0.1)
        case "without the mean":
            return x * torch.rsqrt(x.pow(2) + 0.1)
        case _:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 0.1)


def norm(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6)
    right = x / (x.square().mean(1, keepdim=True) + 0.1).sqrt() * w
    a, sa = piece(x, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", w, [0])
    if how == "of the weights":
        y = a * torch.rsqrt(w.expand(2, 6).pow(2).mean(-1, keepdim=True) + 0.1) * w
    elif how == "no weights":
        y = rms(a, "")
    else:
        y = rms(a, how) * w
    y = gather(y, 0)
    rec.result(y)
    return y, right


def norm_bf16(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6).bfloat16(), rand(2, 6).bfloat16()
    right = rms(x.float(), "").bfloat16() * w
    a, sa = piece(x, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", w, [0])
    match how:
        case "all in bf16":
            y = rms(a, "") * w
        case "squares in bf16":
            y = a.float() * torch.rsqrt(a.pow(2).float().mean(-1, keepdim=True) + 0.1)
            y = y.bfloat16() * w
        case "mean in f64":
            y = a.float() * torch.rsqrt(a.float().pow(2).mean(-1, keepdim=True, dtype=torch.float64) + 0.1).float()
            y = y.bfloat16() * w
        case "weights in f32":
            y = F.rms_norm(a, (6,), w, 0.1)
        case _:
            y = rms(a.float(), "").to(a.dtype) * w
    y = gather(y, 0)
    rec.result(y)
    return y, right


for how in [
    "right",
    "function",
    "root and division",
    "power",
    "eps outside the root",
    "eps outside the inverse root",
    "another eps",
    "no eps",
]:
    case(f"norm/{how}", "norm", norm, how=how)
for how in [
    "eps twice",
    "sum",
    "mean over tok",
    "mean over both",
    "mean of halves",
    "no root",
    "multiplied by the root",
    "cubes",
    "without the mean",
]:
    case(f"norm/{how}", "norm", norm, how=how)
for how in ["of the weights", "no weights"]:
    case(f"norm/{how}", "norm", norm, how=how)
for how in ["right", "all in bf16", "squares in bf16", "mean in f64", "weights in f32"]:
    case(f"norm in bf16/{how}", "norm-bf16", norm_bf16, how=how)


# rows of two tables with the same shape


def embedding(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids, a, b = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6]), rand(1, 10, 6), rand(2, 10, 6)
    right = F.silu(a[ids]) * b[ids]
    mine, start = piece(ids, 0, k, 2)
    rec.input("ids", mine, start)
    rec.input("a", a, [0, 0])
    rec.input("b", b, [0, 0])
    match how:
        case "index":
            y = F.silu(a[mine]) * b[mine]
        case "index_select":
            y = F.silu(a.index_select(0, mine)) * torch.index_select(b, 0, mine)
        case "one table twice":
            y = F.silu(F.embedding(mine, a)) * F.embedding(mine, a)
        case "the next rows":
            y = F.silu(F.embedding(mine, a)) * F.embedding((mine + 1) % 10, b)
        case "half of a table":
            y = F.silu(F.embedding(mine % 5, a[:5])) * F.embedding(mine, b)
        case "columns":
            y = F.silu(F.embedding(mine, a)) * b.index_select(1, mine % 6)[:4, :1]
        case "shorter rows":
            y = F.silu(F.embedding(mine, a, max_norm=1.0)) * F.embedding(mine, b)
        case _:
            y = F.silu(F.embedding(mine, a)) * F.embedding(mine, b)
    y = gather(y, 0)
    rec.result(y)
    return y, right


for how in ["right", "index", "index_select", "one table twice", "the next rows", "half of a table", "columns", "shorter rows"]:
    case(f"embedding/{how}", "embedding", embedding, how=how)


# attention in which two heads share a key and a value. As many heads share one as there are keys, so a mistake with the order fits


def shared(k: torch.Tensor, how: str) -> torch.Tensor:
    """{t, kv, hd} → {kv · g, t, hd}"""
    k = k.transpose(0, 1)
    match how:
        case "repeat_interleave":
            return k.repeat_interleave(2, dim=0)
        case "repeat":
            return k.repeat(2, 1, 1)
        case "expanded in front":
            return k[None].expand(2, 2, 4, 3).reshape(4, 4, 3)
        case "repeated along t":
            return k.repeat_interleave(2, dim=1).view(4, 4, 3)
        case _:
            return k[:, None].expand(2, 2, 4, 3).reshape(4, 4, 3)


def attention(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v = rand(1, 8, 2, 2, 3), rand(2, 4, 2, 3), rand(3, 4, 2, 3)
    right = torch.einsum("akgt,tkd->akgd", torch.einsum("akgd,tkd->akgt", q, k).softmax(-1), v)
    mine, start = piece(q, 0, rank, 2)
    rec.input("q", mine, start)
    rec.input("k", k, [0, 0, 0])
    rec.input("v", v, [0, 0, 0])
    if how == "broadcast":
        y = mine.permute(1, 2, 0, 3) @ k.permute(1, 2, 0)[:, None]
        y = y.softmax(-1) @ v.permute(1, 0, 2)[:, None]
        y = gather(y.permute(2, 0, 1, 3), 0)
        rec.result(y)
        return y, right
    heads = mine.reshape(4, 4, 3).transpose(0, 1)
    keys, values = shared(k, how), shared(v, "" if how == "only keys repeated" else how)
    if how == "only keys repeated":
        keys = shared(k, "repeat")
    if how == "keys for values":
        keys, values = values, keys
    match how:
        case "sdpa":
            y = F.scaled_dot_product_attention(heads, keys, values, scale=1.0)
        case "sdpa with its own scale":
            y = F.scaled_dot_product_attention(heads, keys, values)
        case "sdpa, causal":
            y = F.scaled_dot_product_attention(heads, keys, values, is_causal=True, scale=1.0)
        case "sdpa with a mask":
            y = F.scaled_dot_product_attention(heads, keys, values, attn_mask=torch.eye(4), scale=1.0)
        case "sdpa, keys for values":
            y = F.scaled_dot_product_attention(heads, values, keys, scale=1.0)
        case "softmax over tok":
            y = (heads @ keys.transpose(1, 2)).softmax(1) @ values
        case "summed over the repeats":
            y = (heads @ keys.transpose(1, 2)).softmax(-1) @ values
            y = y.view(2, 2, 4, 3).sum(1, keepdim=True).expand(2, 2, 4, 3).reshape(4, 4, 3)
        case _:
            y = (heads @ keys.transpose(1, 2)).softmax(-1) @ values
    y = gather(y.transpose(0, 1).reshape(4, 2, 2, 3), 0)
    rec.result(y)
    return y, right


for how in [
    "right",
    "repeat_interleave",
    "broadcast",
    "sdpa",
    "repeat",
    "expanded in front",
    "repeated along t",
    "only keys repeated",
    "keys for values",
]:
    case(f"attention/{how}", "attention", attention, how=how)
for how in [
    "sdpa with its own scale",
    "sdpa, causal",
    "sdpa with a mask",
    "sdpa, keys for values",
    "softmax over tok",
    "summed over the repeats",
]:
    case(f"attention/{how}", "attention", attention, how=how)


# a factor in attention, which a program can write in several ways


def scaled(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v = rand(1, 8, 3), rand(2, 4, 3), rand(3, 4, 3)
    right = (q @ k.T / math.sqrt(3)).softmax(-1) @ v
    mine, start = piece(q, 0, rank, 2)
    rec.input("q", mine, start)
    rec.input("k", k, [0, 0])
    rec.input("v", v, [0, 0])
    match how:
        case "power":
            y = (mine @ k.T * 3**-0.5).softmax(-1) @ v
        case "sdpa":
            y = F.scaled_dot_product_attention(mine[None, None], k[None, None], v[None, None])[0, 0]
        case "sdpa of matrices":
            # PyTorch does this one in steps, and scales both q and k
            y = F.scaled_dot_product_attention(mine, k, v)
        case "before the product":
            y = (mine / math.sqrt(3) @ k.T).softmax(-1) @ v
        case "by the square root of t":
            y = (mine @ k.T / math.sqrt(4)).softmax(-1) @ v
        case "multiplied":
            y = (mine @ k.T * math.sqrt(3)).softmax(-1) @ v
        case "by the size":
            y = (mine @ k.T / 3).softmax(-1) @ v
        case "twice":
            y = F.scaled_dot_product_attention(mine[None, None] / math.sqrt(3), k[None, None], v[None, None])[0, 0]
        case "after the softmax":
            y = (mine @ k.T).softmax(-1) / math.sqrt(3) @ v
        case "sdpa without it":
            y = F.scaled_dot_product_attention(mine[None, None], k[None, None], v[None, None], scale=1.0)[0, 0]
        case "none":
            y = (mine @ k.T).softmax(-1) @ v
        case "added":
            y = (mine @ k.T + 1 / math.sqrt(3)).softmax(-1) @ v
        case _:
            y = (mine @ k.T / math.sqrt(3)).softmax(-1) @ v
    y = gather(y, 0)
    rec.result(y)
    return y, right


for how in [
    "right",
    "power",
    "sdpa",
    "sdpa of matrices",
    "before the product",
    "by the square root of t",
    "multiplied",
    "by the size",
    "twice",
]:
    case(f"scaled/{how}", "scaled", scaled, how=how)
for how in ["after the softmax", "sdpa without it", "none", "added"]:
    case(f"scaled/{how}", "scaled", scaled, how=how)


def numbers(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6)
    right = 0.5 - (x.cos() * w.exp() - x.sin() / 3)
    a, start = piece(x, 0, k, 2)
    rec.input("x", a, start)
    rec.input("w", w, [0])
    match how:
        case "the other way round":
            y = 1 - (a.sin() / 3 - a.cos() * w.exp() + 0.5)
        case "without the minus":
            y = 1 + (a.cos() * w.exp() - a.sin() / 3 + 0.5)
        case "minus for plus":
            y = 1 - (a.cos() * w.exp() - a.sin() / 3 - 0.5)
        case "sine and cosine":
            y = 1 - (a.sin() * w.exp() - a.cos() / 3 + 0.5)
        case "twice as much taken away":
            y = 1 - (torch.sub(a.cos() * w.exp(), a.sin() / 3, alpha=2) + 0.5)
        case "minus one":
            y = a.cos() * w.exp() - a.sin() / 3 + 0.5 - 1
        case "in place":
            y = a.cos().mul_(w.exp()).sub_(a.sin().div_(3)).add_(0.5).neg_().add_(1)
        case _:
            y = 1 - (a.cos() * w.exp() - a.sin() / 3 + 0.5)
    y = gather(y, 0)
    rec.result(y)
    return y, right


for how in [
    "right",
    "in place",
    "the other way round",
    "without the minus",
    "minus for plus",
    "sine and cosine",
    "twice as much taken away",
    "minus one",
]:
    case(f"numbers/{how}", "numbers", numbers, how=how)


# the last token, whose scores are all that a model needs


def last(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 8, 6)
    right = x[-1:] @ w.T if how in ("with a batch", "a slice") else x[-1] @ w.T
    mine, start = piece(w, 0, rank, 2)
    rec.input("x", x, [0, 0])
    rec.input("w", mine, start)
    match how:
        case "with a batch":
            y = F.linear(x[None][:, -1], mine)
        case "a slice":
            y = x[-1:] @ mine.T
        case "after the product":
            y = (x @ mine.T)[-1]
        case "the first":
            y = x[0] @ mine.T
        case "the one before":
            y = x[-2] @ mine.T
        case "another shape while it is sent":
            # squeeze_ does not write to the cells that are sent
            y = (x[-1] @ mine.T)[None].contiguous()
            out = torch.empty(2, 4)
            work = dist.all_gather_into_tensor(out, y, async_op=True)
            y.squeeze_(0)
            work.wait()
            y = out.view(-1)
            rec.result(y)
            return y, right
        case "two of them":
            y = x[-2:] @ mine.T
        case _:
            y = x[-1] @ mine.T
    y = gather(y, y.dim() - 1)
    rec.result(y)
    return y, right


for how in [
    "right",
    "with a batch",
    "a slice",
    "after the product",
    "the first",
    "the one before",
    "two of them",
    "another shape while it is sent",
]:
    case(f"last/{how}", "last", last, how=how)


# a table whose rows are divided over the ranks


def rows(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids, table = torch.tensor([3, 4, 0, 7, 5, 3]), rand(1, 8, 4)
    right = table[ids]
    mine, start = piece(table, 0, rank, 2)
    rec.input("ids", ids, [0])
    rec.input("table", mine, start)
    lo, hi = 4 * rank, 4 * rank + 4
    reduce = True
    match how:
        case "new tensors":
            no = torch.logical_or(ids >= hi, ids < lo)
            y = F.embedding((ids - lo).masked_fill(no, 3), mine).masked_fill(no[..., None], 0.0)
        case "taken off first":
            at = ids - lo
            no = (at < 0) | (at >= 4)
            y = torch.where(no[:, None], 0.0, mine.index_select(0, at.masked_fill(no, 0)))
        case "ones where":
            no = (ids < lo) | (ids >= hi)
            y = torch.where(no[:, None], 1.0, F.embedding((ids - lo).masked_fill(no, 0), mine))
        case "no zeros":
            no = (ids < lo) | (ids >= hi)
            y = F.embedding((ids - lo).masked_fill(no, 0), mine)
        case "zeros where the rows are":
            no = (ids < lo) | (ids >= hi)
            y = F.embedding((ids - lo).masked_fill(no, 0), mine).masked_fill(~no[:, None], 0)
        case "a row too many":
            no = (ids < lo) | (ids > hi)
            y = F.embedding((ids - lo).masked_fill(no, 0).clamp(max=3), mine).masked_fill(no[:, None], 0)
        case "a row less":
            no = (ids < lo) | (ids >= hi - 1)
            y = F.embedding((ids - lo).masked_fill(no, 0), mine).masked_fill(no[:, None], 0)
        case "without the start":
            no = (ids < lo) | (ids >= hi)
            y = F.embedding(ids.masked_fill(no, 0) % 4, mine).masked_fill(no[:, None], 0)
        case "the start of another rank":
            no = (ids < lo) | (ids >= hi)
            y = F.embedding((ids - (4 - lo)).masked_fill(no, 0) % 4, mine).masked_fill(no[:, None], 0)
        case "the rows of another rank":
            no = (ids < 4 - lo) | (ids >= 8 - lo)
            y = F.embedding((ids - (4 - lo)).masked_fill(no, 0), mine).masked_fill(no[:, None], 0)
        case "ones":
            no = (ids < lo) | (ids >= hi)
            y = F.embedding((ids - lo).masked_fill(no, 0), mine).masked_fill(no[:, None], 1)
        case "the zeros of other tokens":
            no, other = (ids < lo) | (ids >= hi), (ids.flip(0) < lo) | (ids.flip(0) >= hi)
            y = F.embedding((ids - lo).masked_fill(no, 0), mine).masked_fill(other[:, None], 0)
        case _:
            no = (ids < lo) | (ids >= hi)
            at = ids - lo
            at[no] = 0
            y = F.embedding(at, mine)
            y.masked_fill_(no.unsqueeze(-1), 0)
            reduce = how != "no sum"
    if reduce:
        dist.all_reduce(y)
    rec.result(y)
    return y, right


for how in [
    "right",
    "new tensors",
    "no zeros",
    "zeros where the rows are",
    "a row too many",
    "a row less",
    "without the start",
    "the start of another rank",
]:
    case(f"rows/{how}", "rows", rows, how=how)
for how in ["the rows of another rank", "ones", "the zeros of other tokens", "no sum", "taken off first", "ones where"]:
    case(f"rows/{how}", "rows", rows, how=how)


# numbers that a program puts together in another way than the system. Each entry is one part of
# (silu(x · -0.25) · w + softmax(x · w · 0.3) - (x · 0.6 · w + 2) · 0.5) · 0.7 - 2, before and after `gather`

Part = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
PARTS: dict[str, Part] = {
    "a": lambda x, w: F.silu(x * -0.25) * w,
    "b": lambda x, w: (x * w * 0.3).softmax(-1),
    "c": lambda x, w: (x * 0.6 * w + 2) * 0.5,
    "d": lambda y, _: y * 0.7 - 2,
    "e": lambda y, _: y,
}
CHAINS: dict[str, dict[str, Part]] = {
    "as in the system": {},
    "a sign later": {"a": lambda x, w: F.silu(-(x * 0.25)) * w},
    "two quotients": {"a": lambda x, w: F.silu(x / 2 / -2) * w},
    "less itself": {"a": lambda x, w: F.silu(x * 0.75 - x) * w},
    "a shape in between": {"a": lambda x, w: F.silu(-(x * 0.25).T).T * w},
    "in place": {"a": lambda x, w: F.silu((x * 0.25).neg_()) * w},
    "twice the half": {"b": lambda x, w: (x * w * 0.15 + x * w * 0.15).softmax(-1)},
    "the factor first": {"b": lambda x, w: (x * 0.3 * w).softmax(-1)},
    "the factor of w": {"b": lambda x, w: (x * (w * 0.3)).softmax(-1)},
    "more in every cell": {"b": lambda x, w: (x * w * 0.3 + 5).softmax(-1)},
    "the factor last": {"c": lambda x, w: (x * w * 0.6 + 2) * 0.5},
    "without the bracket": {"c": lambda x, w: x * 0.6 * w * 0.5 + 1},
    "taken from a number": {"d": lambda y, _: -(2 - y * 0.7)},
    "the numbers after": {"d": PARTS["e"], "e": PARTS["d"]},
    "one number after": {"d": lambda y, _: y * 0.7, "e": lambda y, _: y - 2},
    # these are wrong
    "no sign": {"a": lambda x, w: F.silu(x * 0.25) * w},
    "twice as much": {"b": lambda x, w: (x * w * 0.6).softmax(-1)},
    "no factor": {"b": lambda x, w: (x * w).softmax(-1)},
    "the bracket left out": {"c": lambda x, w: x * 0.6 * w * 0.5 + 2},
    "large numbers in between": {"c": lambda x, w: (x * 0.6 * w + 1000002 - 1000000) * 0.5},
    "the factor over all": {"d": lambda y, _: (y - 2) * 0.7},
    "a number less after": {"d": PARTS["e"], "e": lambda y, _: y * 0.7},
}


def chains(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6)

    def upto(p: dict[str, Part], x: torch.Tensor) -> torch.Tensor:
        return p["d"](p["a"](x, w) + p["b"](x, w) - p["c"](x, w), w)

    right = upto(PARTS, x)
    mine, start = piece(x, 0, rank, 2)
    rec.input("x", mine, start)
    rec.input("w", w, [0])
    p = PARTS | CHAINS[how]
    y = p["e"](gather(upto(p, mine), 0), w)
    rec.result(y)
    return y, right


for how in CHAINS:
    case(f"chains/{how}", "chains", chains, how=how)


# rotary embeddings and a causal mask, which a program makes from numbers


type Angles = Callable[[int], torch.Tensor]
type Rope = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
type Mask = Callable[[torch.Tensor], torch.Tensor]
SLOW = math.log(10000) / 2


def halves(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * angle.cos() + torch.cat([-b, a], -1) * angle.sin()


def neighbours(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    a, b = x[..., 0::2], x[..., 1::2]
    return x * angle.cos() + torch.stack([-b, a], -1).flatten(-2) * angle.sin()


def pieces(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Each half by itself, with the angles of one of them."""
    (a, b), t = x.chunk(2, -1), angle[:, :2]
    return torch.cat([a * t.cos() - b * t.sin(), b * t.cos() + a * t.sin()], -1)


def backwards(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * angle.cos() - torch.cat([b, -a], -1) * angle.sin()


def twice(steps: torch.Tensor, start: int = 0) -> torch.Tensor:
    t = (torch.arange(6) + start)[:, None] * steps
    return torch.cat([t, t], -1)


def dropped(s: torch.Tensor, diagonal: int = 1) -> torch.Tensor:
    return s + torch.full((6, 6), -math.inf).triu(diagonal)


EXP: Angles = lambda start: twice(torch.exp(torch.arange(2) * -SLOW), start)
SIDE: Angles = lambda start: twice(torch.exp(torch.arange(2) * -SLOW), start).unflatten(-1, (2, 2)).transpose(-1, -2).flatten(-2)
ROPES: dict[str, dict[str, tuple[Angles, Rope, Mask]]] = {
    "angles": {
        "with exp": (EXP, halves, dropped),
        "with a power": (lambda _: twice(10000.0 ** -(torch.arange(0, 4, 2) / 4)), halves, dropped),
        "one through a power": (lambda _: twice(1.0 / (10000 ** (torch.arange(0, 4, 2).float() / 4))), halves, dropped),
        "with outer": (lambda _: torch.outer(torch.arange(6.0), 10000 ** (-torch.arange(0, 2) / 2)).repeat(1, 2), halves, dropped),
        "filled": (EXP, halves, lambda s: s.masked_fill(torch.ones(6, 6).triu(1).bool(), -math.inf)),
        "filled below": (EXP, halves, lambda s: s.masked_fill(torch.ones(6, 6, dtype=torch.bool).tril() == 0, -math.inf)),
        "numbers compared": (EXP, halves, lambda s: torch.where(torch.arange(6)[None] <= torch.arange(6)[:, None], s, -math.inf)),
        "a number in a tensor": (EXP, halves, lambda s: torch.where(torch.ones(6, 6).tril().bool(), s, torch.tensor(-math.inf))),
        "filled with a tensor": (EXP, halves, lambda s: s.masked_fill(torch.ones(6, 6).triu(1).bool(), torch.tensor(-math.inf))),
        "a minus before the sine": (EXP, backwards, dropped),
        "by halves": (EXP, pieces, dropped),
        # these are wrong
        "by halves with the other sign": (EXP, lambda x, a: pieces(x, -a), dropped),
        "a large number in a tensor": (EXP, halves, lambda s: torch.where(torch.ones(6, 6).tril().bool(), s, torch.tensor(-1.0))),
        "no minus": (EXP, lambda x, a: x * a.cos() + torch.cat([x[..., 2:], x[..., :2]], -1) * a.sin(), dropped),
        "the minus on the other half": (EXP, lambda x, a: x * a.cos() + torch.cat([x[..., 2:], -x[..., :2]], -1) * a.sin(), dropped),
        "neighbours": (SIDE, neighbours, dropped),
        "neighbours with the angles of halves": (EXP, neighbours, dropped),
        "another theta": (lambda _: twice(torch.exp(torch.arange(2) * -SLOW * 1.01)), halves, dropped),
        "steps the other way": (lambda _: twice(torch.exp(torch.arange(1, -1, -1) * -SLOW)), halves, dropped),
        "keys from 1": (lambda start: EXP(start), halves, dropped),
        "itself hidden too": (EXP, halves, lambda s: dropped(s, 2)),
        "the other side hidden": (EXP, halves, lambda s: s + torch.full((6, 6), -math.inf).tril(-1)),
        "a large number": (EXP, halves, lambda s: s + torch.full((6, 6), -1.0).triu(1)),
        "no mask": (EXP, halves, lambda s: s),
        "another scale": (EXP, halves, lambda s: dropped(s / 4)),
        # only the distance between two tokens counts, so this is right
        "all from 1": (lambda start: EXP(1), halves, dropped),
    },
    "turns": {
        "neighbours": (SIDE, neighbours, dropped),
        "halves": (EXP, halves, dropped),
        "halves with the angles of neighbours": (SIDE, halves, dropped),
    },
}


def rope(rec: Recorder, rank: int, of: str, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v, o = rand(1, 2, 6, 4), rand(2, 2, 6, 4), rand(3, 2, 6, 4), rand(4, 3, 2, 4)

    def attend(way: tuple[Angles, Rope, Mask], q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: int) -> torch.Tensor:
        angles, turn, mask = way
        s = turn(q, angles(0)) @ turn(k, angles(start)).transpose(1, 2) / 2
        return (mask(s).softmax(-1) @ v).transpose(0, 1).flatten(1)

    first = next(iter(ROPES[of].values()))
    right = unseen(attend)(first, q, k, v, 0) @ o.flatten(1).T
    parts = {"q": piece(q, 0, rank, 2), "k": piece(k, 0, rank, 2), "v": piece(v, 0, rank, 2), "o": piece(o, 1, rank, 2)}
    for n, (t, start) in parts.items():
        rec.input(n, t, start)
    mine = {n: t for n, (t, _) in parts.items()}
    if how.startswith("is_causal"):
        turned = [halves(mine[n], EXP(0)) for n in "qk"]
        mask = {"attn_mask": torch.ones(6, 6, dtype=torch.bool).tril()} if how.endswith("as a mask") else {"is_causal": True}
        x = F.scaled_dot_product_attention(*turned, mine["v"], **mask).transpose(0, 1).flatten(1)
    else:
        x = attend(ROPES[of][how], mine["q"], mine["k"], mine["v"], int(how == "keys from 1"))
    y = x @ mine["o"].flatten(1).T
    dist.all_reduce(y)
    rec.result(y)
    return y, right


for name, ways in ROPES.items():
    for how in ways:
        case(f"{name}/{how}", name, rope, how=how, of=name)
for how in ["is_causal", "is_causal as a mask"]:
    case(f"angles/{how}", "angles", rope, of="angles", how=how)


def scaled_rows(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids, table, scale = torch.tensor([3, 4, 0, 7, 5, 3]), rand(1, 8, 4), rand(2, 8)
    right = F.silu(table[ids] * scale[ids][:, None])
    (t, start), (s, first) = piece(table, 0, rank, 2), piece(scale, 0, rank, 2)
    rec.input("ids", ids, [0])
    rec.input("table", t, start)
    rec.input("scale", s, first)
    no = (ids < 4 * rank) | (ids >= 4 * rank + 4)
    at = (ids - 4 * rank).masked_fill(no, 0)
    of_scale = at.flip(0) if how == "the numbers of other tokens" else at
    y = F.embedding(at, t)
    if how != "one table only":
        y = y * F.embedding(of_scale, s[:, None])
    if how != "another function":
        y = F.silu(y)
    if how == "a number more":
        y = y + 1
    if how != "no zeros":
        y = y.masked_fill(no[:, None], 0)
    dist.all_reduce(y)
    rec.result(y)
    return y, right


for how in ["rows first", "the numbers of other tokens", "one table only", "another function", "a number more", "no zeros"]:
    case(f"scaled-rows/{how}", "scaled-rows", scaled_rows, how=how)


# one formula with a product, written in many ways


type Written = Callable[..., torch.Tensor]
PRODUCTS: dict[str, Written] = {
    "as in the system": lambda x, w, u, m, c, z: (x * w + u) @ m.T * 0.3 + c * z,
    "without the bracket": lambda x, w, u, m, c, z: (x * w @ m.T + u @ m.T) * 0.3 + c * z,
    "a factor of the matrix": lambda x, w, u, m, c, z: x @ (m * w * 0.3).T + u @ (m * 0.3).T + z * c,
    "a quotient": lambda x, w, u, m, c, z: (x + u / w) @ (m * w).T * 0.3 + c * z,
    "a scaled quotient": lambda x, w, u, m, c, z: (x * 2 + u * 2 / w) @ (m * w * -2).T * -0.075 + c * z,
    "a number in a tensor": lambda x, w, u, m, c, z: (x * w + u) @ m.T * torch.tensor(0.3) + c * z,
    "a number in a tensor with an axis": lambda x, w, u, m, c, z: (x * w + u) @ m.T * torch.tensor([0.3]) + c * z,
    "the matrix first": lambda x, w, u, m, c, z: (m @ (x * w + u).T).T * 0.3 + c * z,
    "two halves": lambda x, w, u, m, c, z: ((x * w + u)[:, :2] @ m[:, :2].T + (x * w + u)[:, 2:] @ m[:, 2:].T) * 0.3 + c * z,
    "two scaled halves": lambda x, w, u, m, c, z: ((x * w + u)[:, :2] * 0.3) @ m[:, :2].T + ((x * w + u)[:, 2:] * 0.3) @ m[:, 2:].T + c * z,
    # these are wrong
    "another number in a tensor": lambda x, w, u, m, c, z: (x * w + u) @ m.T * torch.tensor(0.2) + c * z,
    "another number": lambda x, w, u, m, c, z: (x * w + u) @ m.T * 0.2 + c * z,
    "a number too early": lambda x, w, u, m, c, z: (x * w * 0.3 + u) @ m.T + c * z,
    "a factor of both": lambda x, w, u, m, c, z: (x + u) @ (m * w).T * 0.3 + c * z,
    "another sign": lambda x, w, u, m, c, z: (x * w - u) @ m.T * 0.3 + c * z,
    "a factor twice": lambda x, w, u, m, c, z: (x * w + u) @ m.T * 0.3 + c * z * z,
}


def products(rec: Recorder, rank: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w, u, m, c, z = rand(1, 6, 4), rand(2, 4), rand(3, 6, 4), rand(4, 4, 4), rand(5, 6, 4), rand(6, 4)
    right = unseen(PRODUCTS["as in the system"])(x, w, u, m, c, z).softmax(-1) * z
    given = {
        "x": piece(x, 0, rank, 2),
        "w": (w, [0]),
        "u": piece(u, 0, rank, 2),
        "m": (m, [0, 0]),
        "c": piece(c, 0, rank, 2),
        "z": (z, [0]),
    }
    for n, (t, start) in given.items():
        rec.input(n, t, start)
    if how == "a number after the exchange":
        y = gather(PRODUCTS["as in the system"](*(t for t, _ in given.values())).softmax(-1) * (z * 0.5), 0) * 2
    else:
        y = gather(PRODUCTS[how](*(t for t, _ in given.values())).softmax(-1) * z, 0)
    rec.result(y)
    return y, right


for how in [*PRODUCTS, "a number after the exchange"]:
    case(f"products/{how}", "products", products, how=how)


# the examples in examples/reported-bugs. The system is always the right one


def scalar(rec: Recorder, k: int, wrong: bool) -> tuple[torch.Tensor, torch.Tensor]:
    x, w, b = f64(1, 4, 6), f64(2, 6, 3), f64(3, 3)
    right = x @ w + b
    (a, sa), (c, sc) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("W", c, sc)
    rec.input("b", b, [0])
    s = a @ c
    if wrong:
        s = s + b
        dist.all_reduce(s)
    else:
        dist.all_reduce(s)
        s = s + b
    rec.result(s)
    return s, right


def token(rec: Recorder, k: int, wrong: bool) -> tuple[torch.Tensor, torch.Tensor]:
    h, e = f64(1, 4, 3), f64(2, 3, 6)
    right = (h @ e).topk(1, dim=1).indices
    part, start = piece(e, 1, k, 2)
    rec.input("h", h, [0, 0])
    rec.input("E", part, start)
    logits = h @ part
    if not wrong:
        logits = gather(logits, 1)
    y = logits.topk(1, dim=1).indices
    rec.result(y)
    return y, right


def mean(rec: Recorder, k: int, wrong: bool) -> tuple[torch.Tensor, torch.Tensor]:
    nll, valid = f64(1, 6), torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.float64)
    right = nll @ valid / valid.sum()
    (a, sa), (v, sv) = piece(nll, 0, k, 2), piece(valid, 0, k, 2)
    rec.input("nll", a, sa)
    rec.input("valid", v, sv)
    s, n = a @ v, v @ v
    if wrong:
        y = s / n
        dist.all_reduce(y)
        y = y / 2
    else:
        dist.all_reduce(s)
        dist.all_reduce(n)
        y = s / n
    rec.result(y)
    return y, right


def layout(rec: Recorder, k: int, wrong: bool) -> tuple[torch.Tensor, torch.Tensor]:
    w, x = f64(1, 2, 4, 3), f64(2, 5, 3)
    right = torch.einsum("td,sfd->tfs", x, w)
    part, start = piece(w, 1, k, 2)
    rec.input("w", part, start)
    rec.input("x", x, [0, 0])
    out = torch.empty(8, 3, dtype=torch.float64)
    dist.all_gather_into_tensor(out, part.permute(1, 0, 2).reshape(4, 3))
    # the receiver takes the axes in the other order. The sizes match
    whole = out.view(2, 4, 3).permute(1, 0, 2) if wrong else out.view(4, 2, 3)
    y = (x @ whole.reshape(8, 3).t()).view(5, 4, 2)
    rec.result(y)
    return y, right


def scales(rec: Recorder, k: int, wrong: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Stands for nvfp4, which PyTorch does not have: 16 cells along hidden share the largest one. The system says f32."""

    def rounded(t: torch.Tensor) -> torch.Tensor:
        n = min(16, t.shape[0])
        largest = t.view(-1, n, 8).abs().amax(1, keepdim=True).expand(-1, n, 8).reshape(t.shape) / 7
        return (t / largest).round() * largest

    x, w = rand(1, 6, 32), rand(2, 32, 8)
    right = x @ rounded(w)
    a, sa = piece(x, 1, k, 4)
    part, start = piece(w, 0, k, 4)
    # each device rounds the 8 cells that it has
    part = rounded(part) if wrong else piece(rounded(w), 0, k, 4)[0]
    rec.input("x", a, sa)
    rec.input("w", part, start)
    y = a @ part
    dist.all_reduce(y)
    rec.result(y)
    return y, right


for wrong in [False, True]:
    last = "wrong" if wrong else "right"
    case(f"scalar-added-too-often/{last}", "scalar-added-too-often", scalar, wrong=wrong)
    case(f"token-from-a-piece/{last}", "token-from-a-piece", token, wrong=wrong)
    case(f"mean-of-means/{last}", "mean-of-means", mean, wrong=wrong)
    case(f"pieces-in-another-layout/{last}", "pieces-in-another-layout", layout, wrong=wrong)
    case(f"scales/{last}", "scales", scales, ranks=4, wrong=wrong)


def gathers(rec: Recorder, k: int, order: str, groups: int, overlap: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank 1 can start the second gather first, as a scheduler that only follows `after` may do."""
    a, b = f64(1, 4, 3), f64(2, 4, 3)
    right = a + b
    (p, sp), (q, sq) = piece(a, 0, k, 2), piece(b, 0, k, 2)
    group = [dist.new_group([0, 1], timeout=LIMIT) for _ in range(groups)] * 2
    rec.input("a", p, sp)
    rec.input("b", q, sq)
    second_first = order == "b first" or order == "two orders" and k == 1
    if overlap:
        # both are under way at the same time
        outs = [[torch.empty_like(t) for _ in range(2)] for t in (p, q)]
        works = {j: dist.all_gather(outs[j], (p, q)[j], group=group[j], async_op=True) for j in ((1, 0) if second_first else (0, 1))}
        for j in (0, 1):
            works[j].wait()
        x, y = (torch.cat(out, 0) for out in outs)
    elif second_first:
        y = gather(q, 0, group=group[1])
        x = gather(p, 0, group=group[0])
    else:
        x = gather(p, 0, group=group[0])
        y = gather(q, 0, group=group[1])
    z = x + y
    rec.result(z)
    return z, right


for order in ["one order", "two orders", "b first"]:
    for groups in [1, 2]:
        case(f"gathers-without-order/{order}, groups {groups}", "gathers-without-order", gathers, order=order, groups=groups)
        case(
            f"gathers-without-order/{order}, groups {groups}, overlap",
            "gathers-without-order",
            gathers,
            order=order,
            groups=groups,
            overlap=True,
        )


# cells within bounds, some of which are the cells of another tensor


def extremes(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6)
    right = torch.maximum(x, w).clamp(0, 1).sqrt() + torch.minimum(x, w)
    a, sa = piece(x, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", w, [0])
    match how:
        case "the smaller one":
            y = torch.minimum(a, w)
        case "of minus the cells":
            y = -torch.minimum(-a, -w)
        case _:
            y = torch.maximum(w, a)
    match how:
        case "relu":
            y = F.relu(y).clamp_max(1)
        case "relu with numbers":
            y = 1 - F.relu(1 - F.relu(y))
        case "relu with wrong numbers":
            y = 1 - F.relu(0.5 - F.relu(y))
        case "of minus the cells":
            y = (y * 2).clamp(0, 2) / 2
        case "upper bound first":
            y = y.clamp_max(1).clamp_min(0)
        case "another bound":
            y = y.clamp(0, 0.5)
        case "only one bound":
            y = y.clamp(min=0)
        case "bounds that are tensors":
            y = y.clamp(torch.zeros(6), torch.ones(6))
        case _:
            y = y.clamp(0, 1)
    if how != "no root":
        y = y**0.5 if how == "a power" else y.sqrt()
    y = gather(y + torch.minimum(a, w), 0)
    rec.result(y)
    return y, right


for how in [
    "right",
    "relu",
    "relu with numbers",
    "relu with wrong numbers",
    "of minus the cells",
    "a power",
    "upper bound first",
    "the smaller one",
    "another bound",
    "only one bound",
    "bounds that are tensors",
    "no root",
]:
    case(f"extremes/{how}", "extremes", extremes, how=how)


# −Σ p · log p of a softmax


def entropy(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = rand(1, 4, 6)
    whole = x.softmax(-1)
    right = -(whole * whole.log()).sum(-1)
    a, sa = piece(x, 0, k, 2)
    rec.input("x", a, sa)
    p = a.softmax(-1)
    match how:
        case "log_softmax":
            y = p * F.log_softmax(a, -1)
        case "log1p":
            y = p * torch.log1p(p - 1)
        case "a factor taken off later":
            y = p * ((p * 2).log() - math.log(2))
        case "a factor in the logarithm":
            y = p * (p * 2).log()
        case "to base 2":
            y = p * p.log2()
        case "no logarithm":
            y = p * p
        case "of the input":
            y = p * a.abs().log()
        case "exp for log":
            y = p * p.exp()
        case _:
            y = p * p.log()
    y = gather(-y.sum(-1), 0)
    rec.result(y)
    return y, right


for how in [
    "right",
    "log_softmax",
    "log1p",
    "a factor taken off later",
    "a factor in the logarithm",
    "to base 2",
    "no logarithm",
    "of the input",
    "exp for log",
]:
    case(f"entropy/{how}", "entropy", entropy, how=how)


# sums over the axis that is cut and over the other one


def sums(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6)
    right = (x * w).sum(1) / 2 + x.sum(1)
    a, sa = piece(x, 1, k, 2)
    b, sb = piece(w, 0, k, 2)
    half = torch.tensor(0.5)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    rec.input("half", half, [])
    y = (a * b).sum(0 if how == "other axis" else 1, keepdim=how == "kept")
    if how == "kept":
        y = y.squeeze(1)
    if how == "other axis":
        y = gather(y, 0)[:4]
    match how:
        case "all dimensions":
            s = a.sum()
        case "einsum":
            s = torch.einsum("th->t", a)
        case "mean":
            s = a.mean(-1, keepdim=True).squeeze(1) * a.shape[1]
        case "mean of each piece":
            s = a.mean(-1)
        case _:
            s = a.sum(-1)
    y = y * half
    match how:
        case "each alone":
            dist.all_reduce(y)
            dist.all_reduce(s)
            y = y + s
        case "no reduce":
            y = y + s
        case "reduced twice":
            dist.all_reduce(s)
            y = y + s
            dist.all_reduce(y)
        case _:
            y = y + s
            dist.all_reduce(y)
    rec.result(y)
    return y, right


for how in [
    "right",
    "kept",
    "einsum",
    "mean",
    "mean of each piece",
    "each alone",
    "no reduce",
    "reduced twice",
    "other axis",
    "all dimensions",
]:
    case(f"sums/{how}", "sums", sums, how=how)


# the largest cell along an axis: where a condition hides some, and where the axis is cut


def largest(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    qs, ks, xs = rand(1, 2, 6, 4), rand(2, 2, 6, 4), rand(3, 4, 6)
    hidden = torch.ones(6, 6, dtype=torch.bool).triu(1)
    right = (qs @ ks.mT).masked_fill(hidden, -math.inf).amax(-1) + xs.amax(0)
    q, sq = piece(qs, 0, k, 2)
    c, sc = piece(ks, 0, k, 2)
    x, sx = piece(xs, 0, k, 2)
    rec.input("q", q, sq)
    rec.input("k", c, sc)
    rec.input("x", x, sx)
    s = q @ c.mT
    if how != "no mask":
        s = s + torch.full((6, 6), -math.inf).triu(1)
    match how:
        case "max":
            m = s.max(-1).values
        case "kept":
            m = s.amax(-1, keepdim=True).squeeze(-1)
        case "the smallest":
            m = s.amin(-1)
        case "over tok":
            m = s.amax(-2)
        case _:
            m = s.amax(-1)
    if how == "a piece each":
        top = x.amax(0)
        dist.all_reduce(top, dist.ReduceOp.MAX)
    elif how == "only its piece":
        top = x.amax(0)
    else:
        top = gather(x, 0).amax(0)
    y = gather(m + top, 0)
    rec.result(y)
    return y, right


for how in ["right", "max", "kept", "a piece each", "only its piece", "no mask", "the smallest", "over tok"]:
    case(f"largest/{how}", "largest", largest, how=how)


# the largest cells along an axis and where they are, and what is read with these numbers. The system returns all three


def chosen(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    ss, w = rand(1, 6, 4), rand(2, 4, 3)
    vs, at = ss.topk(2)
    right = torch.cat([(vs.softmax(-1).unsqueeze(-1) * w[at]).sum(-2), vs, at], -1)
    s, place = piece(ss, 0, k, 2)
    rec.input("s", s, place)
    rec.input("w", w, [0, 0])
    match how:
        case "sorted":
            v, i = s.sort(-1, descending=True)
            v, i = v[:, :2], i[:, :2]
        case "one by one":
            first, a = s.max(-1)
            second, b = s.scatter(-1, a.unsqueeze(-1), -math.inf).max(-1)
            v, i = torch.stack([first, second], -1), torch.stack([a, b], -1)
        case "scaled":
            v, i = (s * 2).topk(2)
            v = v / 2
        case "the smallest":
            v, i = s.topk(2, largest=False)
        case _:
            v, i = s.topk(2)
    share = v.softmax(-1)
    rows = w[i.flip(-1) if how == "the other expert" else i]
    y = (share.unsqueeze(1) @ rows).squeeze(1)
    all_of = [gather(x.contiguous(), 0) for x in (y, v, i)]
    if how == "swapped":
        all_of = [all_of[0], all_of[2], all_of[1]]
    for x in all_of:
        rec.result(x)
    return unseen(torch.cat)(all_of, -1), right


for how in ["right", "sorted", "one by one", "scaled", "the smallest", "the other expert", "swapped"]:
    case(f"chosen/{how}", "chosen", chosen, how=how)


# the MLP that is cut along ffn once more, and the `Recorder` learns the inputs and the result from the module or the function


class Mlp(torch.nn.Module):
    """As `nn.Linear` keeps them, so that the axes of both weights are the other way round than in the system."""

    def __init__(self, up: torch.Tensor, down: torch.Tensor, reduce: bool) -> None:
        super().__init__()
        self.up_proj, self.down_proj = (torch.nn.Linear(*w.shape[::-1], bias=False) for w in (up, down))
        self.up_proj.weight.data, self.down_proj.weight.data = up, down
        self.register_buffer("steps", torch.zeros(1))
        self.reduce = reduce

    def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        y = self.down_proj(F.silu(self.up_proj(x)))
        if self.reduce:
            dist.all_reduce(y)
        return y


NAMES = {"up_proj.weight": "up", "down_proj.weight": "down"}


def by_itself(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, up, down = rand(1, 8, 4), rand(2, 4, 16), rand(3, 16, 4)
    model = rec._model
    with torch.no_grad():
        if model is None:
            u, d = piece(up, 1, k, 2)[0], piece(down, 0, k, 2)[0]
            y = rec.call(small, x, u, down=d)
        elif how == "once more":
            model(x)
            y = model(x)
        else:
            y = model(x=x) if how == "by keyword" else model(x)
    return y, unseen(lambda: F.silu(x @ up) @ down)()


def small(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    y = F.silu(x @ up) @ down
    dist.all_reduce(y)
    return y


def of_rank(k: int, how: str) -> dict[str, object]:
    """What `Recorder` is given."""
    if how == "function":
        return {}
    mine = 0 if how == "same piece" else k
    up, down = piece(rand(2, 4, 16), 1, mine, 2)[0], piece(rand(3, 16, 4), 0, mine, 2)[0]
    names = {"no names": {}, "names exchanged": dict(zip(NAMES, ["down", "up"], strict=True))}.get(how, NAMES)
    return {"model": Mlp(up.t().contiguous(), down.t().contiguous(), how != "no reduce"), "names": names}


OPENED: dict[str, Callable[[int], dict[str, object]]] = {}
for how in ["right", "by keyword", "function", "no names", "names exchanged", "no reduce", "same piece", "once more"]:
    case(f"module/{how}", "cut-ffn", by_itself, how=how)
    OPENED[f"module/{how}"] = functools.partial(of_rank, how=how)


# two stages of a pipeline on four ranks: 0 and 1 compute wide, and 2 and 3 what comes after it


def stages(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, up, down = rand(1, 8, 8), rand(2, 8, 16), rand(3, 16, 8)
    right = F.silu(x @ up) @ down + x
    (u, su), (d, sd) = piece(up, 1, k % 2, 2), piece(down, 0, k % 2, 2)
    groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    to, other = (3 - k, 3 - k) if how == "to the other one" else (k + 2, k - 2)
    tags = (7, 8) if "tags" in how else (0, 0)
    if k < 2:
        rec.input("x", x, [0, 0])
        rec.input("up", u, su)
        wide = x @ u if how == "sent too early" else F.silu(x @ u)
        match how:
            case "nothing sent" | "only one received":
                works = [] if how == "nothing sent" else [dist.isend(wide, to), dist.isend(x, to)]
            case "blocking":
                dist.send(wide, to)
                dist.send(x, to)
                works = []
            case "batch":
                works = dist.batch_isend_irecv([dist.P2POp(dist.isend, t, to) for t in (wide, x)])
            case "x later" | "other tags, in another order":
                works = [dist.isend(x, to, tag=tags[1]), dist.isend(wide, to, tag=tags[0])]
            case "by a factor":
                works = [dist.isend(wide / 2, to), dist.isend(x, to)]
            case "in two parts":
                works = [dist.isend(t.contiguous(), to) for t in (wide[:4], wide[4:], x)]
            case "in one message":
                works = [dist.isend(torch.stack([wide, x]), to)]
            case "one more":
                works = [dist.isend(t, to) for t in (wide, x, wide)]
            case _:
                works = [dist.isend(wide, to, tag=tags[0]), dist.isend(x, to, tag=tags[1])]
        [w.wait() for w in works]
        return x, x  # it has no result
    rec.input("down", d, sd)
    new = torch.zeros if how in ("nothing sent", "only one received") else torch.empty
    wide, x1 = new(8, 8), new(8, 8)
    match how:
        case "nothing sent":
            works = []
        case "only one received":
            works = [dist.irecv(wide, other)]
        case "blocking":
            dist.recv(wide, other)
            dist.recv(x1, other)
            works = []
        case "batch":
            works = dist.batch_isend_irecv([dist.P2POp(dist.irecv, t, other) for t in (wide, x1)])
        case "received in the other order":
            works = [dist.irecv(x1, other), dist.irecv(wide, other)]
        case "x later":
            works = [dist.irecv(x1, other), dist.irecv(wide, other)]
        case "in two parts":
            a, b = new(4, 8), new(4, 8)
            [dist.recv(t, other) for t in (a, b, x1)]
            wide, works = torch.cat([a, b]), []
        case "in one message":
            both = new(2, 8, 8)
            dist.recv(both, other)
            (wide, x1), works = both.unbind(0), []
        case "one more":
            works = [dist.irecv(t, other) for t in (wide, x1, new(8, 8))]
        case _:
            works = [dist.irecv(wide, other, tag=tags[0]), dist.irecv(x1, other, tag=tags[1])]
    [w.wait() for w in works]
    y = (wide * 2 if how == "by a factor" else wide) @ d
    dist.all_reduce(y, group=groups[1])
    y = y + (wide if how == "wide for x" else x1)
    rec.result(y)
    return y, right


for how in [
    "right",
    "blocking",
    "batch",
    "x later",
    "with tags",
    "other tags, in another order",
    "by a factor",
    "in two parts",
    "in one message",
    "one more",
]:
    case(f"stages/{how}", "stages", stages, 4, how=how)
for how in ["received in the other order", "to the other one", "sent too early", "nothing sent", "only one received", "wide for x"]:
    case(f"stages/{how}", "stages", stages, 4, how=how)


# 5 tokens for two ranks: 3 and 2, or 3 and 3 with one that is padded


def padded(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = rand(1, 5, 4)
    rec.input("x", x, [0, 0])
    size = 2 if how == "cells left out" else 3
    mine = x[k * size : (k + 1) * size]
    if how == "padded first":
        p = F.pad(x, (0, 0, 0, 1))[k * 3 : k * 3 + 3].softmax(-1)
    else:
        p = F.pad(mine.softmax(0 if how == "over tok" else -1), (0, 0, 0, 3 - len(mine)))
    out = [torch.empty(3, 4) for _ in range(2)]
    dist.all_gather(out, p)
    y = torch.cat(out[::-1] if how == "backwards" else out)
    if how != "not trimmed":
        y = y[1:] if how == "trimmed in front" else y[:5]
    rec.result(y)
    return y, x.softmax(-1)


for how in ["right", "padded first", "over tok", "backwards", "not trimmed", "trimmed in front", "cells left out"]:
    case(f"padded/{how}", "padded", padded, how=how)


def padded_piece(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = rand(1, 5, 4)
    rec.input("x", x, [0, 0])
    mine = x[3 * k : 3 * k + 3]
    right = mine.softmax(-1)
    match how:
        case "right":
            y = right
        case "with zeros":
            y = right = F.pad(right, (0, 0, 0, 3 - len(mine)))
        case "with other cells":  # softmax makes 1/4 of the padding
            y, right = F.pad(mine, (0, 0, 0, 3 - len(mine))).softmax(-1), F.pad(right, (0, 0, 0, 3 - len(mine)))
        case "the other piece":
            y = (x[:3] if k else x[3:]).softmax(-1)
    rec.result(y)
    return y, right


for how in ["right", "with zeros", "with other cells", "the other piece"]:
    case(f"padded piece/{how}", "padded-piece", padded_piece, how=how)


# a whole layer with 5 tokens for two ranks, each of which makes the angles and the mask of its own tokens


def layer(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = rand(1, 5, 8)
    sizes = {
        "w1": (8,),
        "w2": (8,),
        "wq": (8, 2, 4),
        "wk": (8, 2, 4),
        "wv": (8, 2, 4),
        "wo": (2, 4, 8),
        "wg": (8, 6),
        "wu": (8, 6),
        "wd": (6, 8),
        "bd": (8,),
    }
    w = {n: rand(seed, *size) for seed, (n, size) in enumerate(sizes.items(), 2)}

    def norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w

    def turned(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        angle = pos[:, None, None] * torch.exp(torch.arange(2) * (-math.log(10000) / 2))
        angle = torch.cat([angle, angle], -1)
        return x * angle.cos() + torch.cat([-x[..., 2:], x[..., :2]], -1) * angle.sin()

    def rows(x: torch.Tensor) -> torch.Tensor:
        whole = gather(F.pad(x, [0, 0] * (x.dim() - 1) + [0, 3 - len(x)]), 0)
        return whole if how == "padding is seen" and x.dim() == 3 else whole[:5]

    def block(x: torch.Tensor, pos: torch.Tensor, rows: Callable[[torch.Tensor], torch.Tensor], how: str) -> torch.Tensor:
        a = norm(x, w["w1"])
        q, key, v = ((a @ w[n].flatten(1)).view(-1, 2, 4) for n in ["wq", "wk", "wv"])
        at = torch.arange(len(x)) if how == "positions from 0" else pos
        q, key, v = (t.transpose(0, 1) for t in [turned(q, at), rows(turned(key, at)), rows(v)])
        last = pos + 1 if how == "mask one further" else pos
        hidden = torch.arange(key.shape[1]) > last[:, None]
        if how == "padding is seen":
            hidden = hidden & (torch.arange(6) < 5)
        if how == "padded, sdpa":
            y = F.scaled_dot_product_attention(q[None], key[None], v[None], attn_mask=~hidden)[0]
        else:
            y = (q @ key.transpose(1, 2) / 2).masked_fill(hidden, -math.inf).softmax(-1) @ v
        x = x + y.transpose(0, 1).flatten(1) @ w["wo"].flatten(0, 1)
        m = norm(x, w["w2"])
        return x + F.linear(F.silu(m @ w["wg"]) * (m @ w["wu"]), w["wd"].T, w["bd"])

    right = unseen(block)(x, unseen(torch.arange)(5), lambda t: t, "right")
    rec.input("x", x, [0, 0])
    for n, t in w.items():
        rec.input(n, t, [0] * t.dim())
    mine, pos = x[3 * k : 3 * k + 3], torch.arange(3) + 3 * k
    if how == "padded, sdpa":
        mine = F.pad(mine, (0, 0, 0, 3 - len(mine)))
    y = rows(block(mine, pos[: len(mine)], rows, how))
    rec.result(y)
    return y, right


for how in ["right", "padded, sdpa", "positions from 0", "mask one further", "padding is seen"]:
    case(f"layer/{how}", "layer", layer, how=how)


# tensors that PyTorch divides by itself


def divided(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    four = "four" in how
    ranks = torch.arange(4).view(2, 2) if four else torch.tensor([1, 0] if how == "mlp, ranks in another order" else [0, 1])
    mesh = unseen(DeviceMesh)("cpu", ranks.t() if how == "mlp on four, the other way round" else ranks)

    def give(t: torch.Tensor, *on: Placement) -> DTensor:
        return unseen(distribute_tensor)(t.contiguous(), mesh, on, src_data_rank=None)

    def whole(y: DTensor) -> torch.Tensor:
        return y.to_local() if "not reduced" in how else y.full_tensor()

    def mlp(x: DTensor, up: DTensor, down: DTensor) -> torch.Tensor:
        y = F.linear(x, up)
        return whole(F.linear(y if how == "mlp, no silu" else F.silu(y), down))

    every = Replicate()
    if how.startswith("table"):
        ids, table = torch.tensor([3, 4, 0, 7, 5, 3]), rand(1, 8, 4)
        given = {"ids": give(ids, every), "table": give(table, Shard(0))}
        if how == "table, said by hand":
            for n, t in given.items():
                rec.input(n, t)
            y = whole(F.embedding(*given.values()))
            rec.result(y)
        else:
            y = rec.call(lambda ids, table: whole(F.embedding(ids, table)), **given)
        return y, table[ids]
    if how == "padded":
        x = rand(1, 5, 4)
        return rec.call(lambda x: whole(x.redistribute(placements=[Shard(0)]).softmax(-1)), x=give(x, every)), x.softmax(-1)
    x, up, down = rand(1, 8, 4), rand(2, 4, 16), rand(3, 16, 4)
    right = F.silu(x @ up) @ down
    if four:
        return rec.call(mlp, give(x, Shard(0), every), give(up.t(), every, Shard(0)), give(down.t(), every, Shard(1))), right
    # a weight that every rank has a part of, such as after a product that nobody has added up
    first = unseen(DTensor.from_local)(up.t() / 2, mesh, [Partial()]) if how == "mlp, a weight in parts" else give(up.t(), Shard(0))
    return rec.call(mlp, give(x, every), first, give(down.t(), Shard(1))), right


for how in ["table", "table, said by hand", "table, not reduced", "mlp", "mlp, not reduced", "mlp, no silu", "mlp, ranks in another order"]:
    case(f"divided/{how}", "rows" if "table" in how else "cut-ffn", divided, how=how)
case("divided/mlp, a weight in parts", "cut-ffn", divided, how="mlp, a weight in parts")
for how in ["mlp on four", "mlp on four, the other way round"]:
    case(f"divided/{how}", "on-four", divided, 4, how=how)
case("divided/padded", "padded", divided, how="padded")


# an exchange of another kind than in the system, with the same values


def gathered_sum(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The system adds up y in an `all_reduce`."""
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    y = a @ b
    parts, whole = [torch.empty_like(y) for _ in range(2)], torch.empty(12, 8)
    if how in ("one tensor", "one tensor, the mean", "functional", "along the tokens"):
        if how == "functional":
            whole = fc.all_gather_tensor(y, 0, dist.group.WORLD)
        else:
            dist.all_gather_into_tensor(whole, y)
        each = whole.view(2, 6, 8)
        y = each.mean(0) if "mean" in how else whole.view(6, 2, 8).sum(1) if "tokens" in how else each.sum(0)
    else:
        dist.all_gather(parts, y)
        match how:
            case "stack":
                y = torch.stack(parts).sum(0)
            case "stack at the end":
                y = torch.stack(parts, -1).sum(-1)
            case "sum":
                y = sum(parts, torch.zeros(()))
            case "in place":
                y = torch.zeros(6, 8)
                for p in parts:
                    y += p
            case "the turned ones":
                y = (parts[1].t() + parts[0].t()).t()
            case "one twice":
                y = parts[0] + parts[0]
            case "only its own":
                y = parts[k]
            case "the first":
                y = parts[0]
            case "added again":
                y = parts[0] + parts[1] + parts[1]
            case "the difference":
                y = parts[0] - parts[1]
            case "silu of each":
                y = F.silu(parts[0]) + F.silu(parts[1])
            case "and reduced":
                y = parts[0] + parts[1]
                dist.all_reduce(y)
            case "one rank forgets":
                y = parts[0] + parts[1] if k == 0 else parts[1]
            case "one rank gathers":
                y = parts[0] + parts[1]
            case "not used, and reduced":
                dist.all_reduce(y)
            case _:
                y = parts[0] + parts[1]
    rec.result(y)
    return y, x @ w


for how in ["parts", "stack", "stack at the end", "sum", "in place", "the turned ones", "one tensor", "functional"]:
    case(f"kinds/sum, {how}", "product", gathered_sum, how=how)
for how in [
    "one twice",
    "only its own",
    "the first",
    "added again",
    "the difference",
    "silu of each",
    "and reduced",
    "one rank forgets",
    "one tensor, the mean",
    "along the tokens",
    "not used, and reduced",
]:
    case(f"kinds/sum, {how}", "product", gathered_sum, how=how)


def one_rank_gathers(rec: Recorder, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    y = a @ b
    if k == 0:
        dist.all_reduce(y)
    else:
        y = gather(y, 0).view(2, 6, 8).sum(0)
    rec.result(y)
    return y, x @ w


case("kinds/sum, one rank gathers", "product", one_rank_gathers)


def reduced_pieces(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The system puts the pieces together in an `all_gather`."""
    x = rand(1, 8, 4)
    a, start = piece(x, 0, k, 2)
    rec.input("x", a, start)
    a = F.silu(a)
    at = {"other order": 1 - k, "both first": 0}.get(how, k)
    y = torch.zeros(8, 4)
    match how:
        case "pad":
            y = F.pad(a, (0, 0, 4 * k, 4 - 4 * k))
        case "cat":
            y = torch.cat([torch.zeros(4 * k, 4), a, torch.zeros(4 - 4 * k, 4)])
        case "a dimension for the ranks":
            y = torch.zeros(2, 4, 4)
            y[k] = a
        case "ones":
            y = torch.ones(8, 4)
            y[4 * k : 4 * k + 4] = a
        case "other columns":
            y = torch.zeros(4, 8)
            y[:, 4 * k : 4 * k + 4] = a
            y = y.view(8, 4)
        case "written twice":
            y[4 * k : 4 * k + 4] = a
            y[4 - 4 * k : 8 - 4 * k] = a
        case "one rank twice":
            y[4 * at : 4 * at + 4] = 2 * a if k else a
        case _:
            y[4 * at : 4 * at + 4] = a
    match how:
        case "no reduce":
            pass
        case "max":
            dist.all_reduce(y, op=dist.ReduceOp.MAX)
        case "functional":
            y = fc.all_reduce(y, "sum", dist.group.WORLD)
        case "reduced twice":
            dist.all_reduce(y)
            dist.all_reduce(y)
        case _:
            dist.all_reduce(y)
    y = y.view(8, 4)
    rec.result(y)
    return y, F.silu(x)


for how in [
    "slice",
    "pad",
    "cat",
    "a dimension for the ranks",
    "functional",
    "other order",
    "both first",
    "ones",
    "other columns",
    "written twice",
    "one rank twice",
    "no reduce",
    "max",
    "reduced twice",
]:
    case(f"kinds/pieces, {how}", "gathered", reduced_pieces, how=how)


def in_groups(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Both kinds on four ranks: a sum in each node, and then the pieces of the nodes."""
    x, w = rand(1, 4, 8), rand(2, 8, 4)
    node, chip = divmod(k, 2)
    a, sa = piece(piece(x, 0, node, 2)[0], 1, chip, 2)
    b, sb = piece(w, 0, chip, 2)
    rec.input("x", a, [2 * node, sa[1]])
    rec.input("w", b, sb)
    nodes = [dist.new_group(g) for g in ([0, 1], [2, 3])]
    across = [dist.new_group(g) for g in ([0, 2], [1, 3])]
    inner, outer = nodes[node], across[chip]
    y = a @ b
    if how in ("sum", "both"):
        parts = [torch.empty_like(y) for _ in range(2)]
        dist.all_gather(parts, y, group=inner)
        y = parts[0] + parts[1]
    elif how == "sum over the other ranks":
        parts = [torch.empty_like(y) for _ in range(2)]
        dist.all_gather(parts, y, group=outer)
        y = parts[0] + parts[1]
    elif how == "sum over all":
        parts = [torch.empty_like(y) for _ in range(4)]
        dist.all_gather(parts, y)
        y = parts[2 * node] + parts[2 * node + 1]
    elif how == "sum in one node" and node:
        y = gather(y, 0, inner).view(2, 2, 4).sum(0)
    else:
        dist.all_reduce(y, group=inner)
    if how in ("pieces", "both", "pieces over all"):
        out = torch.zeros(4, 4)
        out[2 * node : 2 * node + 2] = y / 2 if how == "pieces over all" else y
        dist.all_reduce(out, group=None if how == "pieces over all" else outer)
        y = out
    else:
        y = gather(y, 0, outer)
    rec.result(y)
    return y, x @ w


for how in ["neither", "sum", "pieces", "both", "sum in one node", "sum over the other ranks", "sum over all", "pieces over all"]:
    case(f"kinds/groups, {how}", "sum-and-gather", in_groups, 4, how=how)


def four_parts(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Two sums, one after the other."""
    x, w, v = rand(1, 3, 8), rand(2, 8, 8), rand(3, 8, 2)
    (a, sa), (b, sb), (c, sc) = piece(x, 1, k, 4), piece(w, 0, k, 4), piece(v, 0, k, 4)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    rec.input("v", c, sc)

    def add(y: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        p = [torch.empty_like(y) for _ in range(4)]
        dist.all_gather(p, y)
        match how:
            case "in pairs":
                return (p[3] + p[1]) + (p[0] + p[2])
            case "without one":
                return p[0] + p[1] + p[2]
            case "one twice":
                return p[0] + p[1] + p[2] + p[2]
            case "of both sums" if other is not None:
                return p[0] + p[1] + p[2] + other[:, : y.shape[1]]
            case _:
                return sum(p)

    y = add(a @ b)
    z = add(y[:, 2 * k : 2 * k + 2] @ c, y)
    rec.result(z)
    return z, unseen(torch.linalg.multi_dot)([x, w, v])


for how in ["one after the other", "in pairs", "without one", "one twice", "of both sums"]:
    case(f"kinds/four parts, {how}", "two-sums", four_parts, 4, how=how)


def turned_parts(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The parts of a sum in another order than that of the ranks."""
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    p = [torch.empty(6, 8) for _ in range(2)]
    dist.all_gather(p, a @ b)
    match how:
        case "stack":
            y = torch.stack([p[1], p[0]]).sum(0)
        case "cat":
            y = torch.cat([p[1], p[0]]).view(2, 6, 8).sum(0)
        case "flip":
            y = torch.stack(p).flip(0).sum(0)
        case "one twice":
            y = torch.stack([p[1], p[1]]).sum(0)
        case "tokens flipped":
            y = torch.stack(p).flip(1).sum(0)
        case "the first":
            y = torch.stack([p[1], p[0]])[0]
        case "one by one" | "the same one twice":
            turned = torch.stack(p).flip(0)
            y = turned[0] + (turned[1] if how == "one by one" else p[1])
        case "chunks":
            first, second = torch.cat(p).flip(0).chunk(2)
            y = (first + second).flip(0)
        case "rolled" | "rolled, one twice":
            turned = torch.stack(p).roll(3, 0)
            y = turned.sum(0) if how == "rolled" else turned[0] + p[1]
        case "multiplied":
            y = torch.stack(p).prod(0)
        case "numbers":
            y = torch.stack(p)[torch.tensor([1, 0])].sum(0)
        case "halves":
            half = torch.stack(p)[k]
            dist.all_reduce(half)
            y = half
        case _:
            raise ValueError(how)
    rec.result(y)
    return y, x @ w


for how in [
    "stack",
    "cat",
    "flip",
    "one twice",
    "tokens flipped",
    "the first",
    "one by one",
    "the same one twice",
    "chunks",
    "rolled",
    "rolled, one twice",
    "multiplied",
    "numbers",
    "halves",
]:
    case(f"kinds/turned, {how}", "product", turned_parts, how=how)


def windows(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A depthwise convolution that sees no later tokens. Each rank has half of the channels."""
    x, w, v = rand(1, 2, 4, 8), rand(2, 4, 4), rand(3, 4)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    rec.input("v", v, [0])
    c = v[2 * k : 2 * k + 2] if how != "the numbers of the other rank" else v[2 - 2 * k : 4 - 2 * k]
    f = b[:, None]
    match how:
        case "pad":
            y = F.conv1d(F.pad(a, (3, 0)), f, groups=2) + c[:, None]
        case "cut off" | "the numbers of the other rank":
            y = F.conv1d(a, f, c, padding=3, groups=2)[..., :-3]
        case "cut off at the other end":
            y = F.conv1d(a, f, c, padding=3, groups=2)[..., 3:]
        case "cut off at both ends":
            y = F.conv1d(a, f, c, padding=3, groups=2)[..., 1:-2]
        case "turned round":
            y = F.conv1d(F.pad(a, (3, 0)), f.flip(2), c, groups=2)
        case "ones in front":
            y = F.conv1d(F.pad(a, (3, 0), value=1.0), f, c, groups=2)
        case "two cells apart":
            y = F.conv1d(F.pad(a, (6, 0)), f, c, dilation=2, groups=2)
        case _:
            raise ValueError(how)
    y = gather(y, 1)
    rec.result(y)
    return y, unseen(lambda: F.conv1d(F.pad(x, (3, 0)), w[:, None], v, groups=4))()


for how in [
    "pad",
    "cut off",
    "the numbers of the other rank",
    "cut off at the other end",
    "cut off at both ends",
    "turned round",
    "ones in front",
    "two cells apart",
]:
    case(f"windows/{how}", "windows", windows, how=how)


def two_windows(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A convolution of images. Each rank has half of the channels that are summed."""
    x, w = rand(1, 2, 4, 9, 7), rand(2, 6, 4, 3, 3)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 1, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    match how:
        case "padding":
            y = F.conv2d(a, b, stride=(2, 1), padding=1)
        case "pad":
            y = F.conv2d(F.pad(a, (1, 1, 1, 1)), b, stride=(2, 1))
        case "pad at the end":
            y = F.conv2d(F.pad(a, (0, 1, 0, 1)), b, stride=(2, 1), padding=1)[:, :, :5, :7].contiguous()
        case "rows for columns":
            y = F.conv2d(a, b.transpose(2, 3), stride=(2, 1), padding=1)
        case "one row later":
            y = F.conv2d(F.pad(a, (1, 1, 0, 2)), b, stride=(2, 1))
        case _:
            raise ValueError(how)
    dist.all_reduce(y)
    y = y.permute(0, 2, 3, 1)
    rec.result(y)
    return y, unseen(lambda: F.conv2d(x, w, stride=(2, 1), padding=1).permute(0, 2, 3, 1))()


for how in ["padding", "pad", "pad at the end", "rows for columns", "one row later"]:
    case(f"two windows/{how}", "two-windows", two_windows, how=how)


def largest_of_windows(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = rand(1, 4, 3, 9, 5)
    a, sa = piece(x, 0, k, 2)
    rec.input("x", a, sa)
    match how:
        case "pool":
            y = F.max_pool2d(a, 3, 2, 1)
        case "pad":
            y = F.max_pool2d(F.pad(a, (1, 1, 1, 1), value=-math.inf), 3, 2)
        case "zeros around":
            y = F.max_pool2d(F.pad(a, (1, 1, 1, 1)), 3, 2)
        case "one later":
            y = F.max_pool2d(F.pad(a, (0, 2, 0, 2), value=-math.inf), 3, 2)
        case "smallest":
            y = -F.max_pool2d(-a, 3, 2, 1)
        case "rows, then columns":
            y = F.max_pool2d(F.max_pool2d(a, (3, 1), (2, 1), (1, 0)), (1, 3), (1, 2), (0, 1))
        case _:
            raise ValueError(how)
    y = gather(y, 0)
    rec.result(y)
    return y, unseen(lambda: F.max_pool2d(x, 3, 2, 1))()


for how in ["pool", "pad", "zeros around", "one later", "smallest", "rows, then columns"]:
    case(f"largest of windows/{how}", "largest-of-windows", largest_of_windows, how=how)


def mean_of_windows(rec: Recorder, _: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = rand(1, 2, 3, 8)
    rec.input("x", x, [0, 0, 0])
    match how:
        case "pool":
            y = F.avg_pool1d(x, 3, 1, 1)
        case "only what is there":
            y = F.avg_pool1d(x, 3, 1, 1, count_include_pad=False)
        case "sum":
            y = F.avg_pool1d(x, 3, 1, 1) * 3
        case _:
            raise ValueError(how)
    rec.result(y)
    return y, unseen(F.avg_pool1d)(x, 3, 1, 1)


for how in ["pool", "only what is there", "sum"]:
    case(f"mean of windows/{how}", "mean-of-windows", mean_of_windows, 1, how=how)


def not_contiguous(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """An `all_reduce` of a tensor whose cells do not stand one after the other. Gloo takes the first cells of the memory then."""
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    y = a @ b
    match how:
        case "columns" | "columns, copied" | "columns, functional":
            y = torch.cat([y, y], 1)[:, :8]
        case "turned" | "turned on one rank":
            y = (b.t() @ a.t()).t() if how == "turned" or k == 1 else y
        case "the first rows":
            y = torch.cat([y, y])[:6]
        case _:
            raise ValueError(how)
    if how == "columns, functional":
        y = fc.all_reduce(y, "sum", dist.group.WORLD)
    else:
        y = y.contiguous() if how == "columns, copied" else y
        dist.all_reduce(y)
    rec.result(y)
    return y, x @ w


for how in ["columns", "columns, copied", "columns, functional", "turned", "turned on one rank", "the first rows"]:
    case(f"not contiguous/{how}", "product", not_contiguous, how=how)


def scattered_sum(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The system adds up s in an `all_reduce`, and then each device goes on with its rows of it."""
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    s, own = a @ b, torch.empty(3, 8)
    right = unseen(torch.mm)(x, w)
    lists = (
        "list",
        "in another order",
        "one rank gives them in another order",
        "each alone",
        "columns of a larger tensor",
        "into columns of a larger tensor",
    )
    rows = list(s.chunk(2)) if how in lists else []
    match how:
        case "list" | "one rank gives them in another order" | "in another order":
            exchanged = how == "in another order" or how != "list" and k == 1
            dist.reduce_scatter(own, rows[::-1] if exchanged else rows)
        case "functional":
            own = fc.reduce_scatter_tensor(s, "sum", 0, dist.group.WORLD)
        case "async":
            dist.reduce_scatter_tensor(own, s, async_op=True).wait()
        case "async, used before wait":
            work = dist.reduce_scatter_tensor(own, s, async_op=True)
            early = own * 1.0
            work.wait()
            own = early
        case "async, written before wait":
            work = dist.reduce_scatter_tensor(own, s, async_op=True)
            s.zero_()
            work.wait()
        case "max":
            dist.reduce_scatter_tensor(own, s, op=dist.ReduceOp.MAX)
        case "after the sum":
            dist.all_reduce(s)
            dist.reduce_scatter_tensor(own, s)
        case "each alone":
            alone = [dist.new_group([r]) for r in range(2)]
            dist.reduce_scatter(own, [rows[k]], group=alone[k])
        case "columns of a larger tensor":
            dist.reduce_scatter(own, [torch.cat([r, r], 1)[:, :8] for r in rows])
        case "into columns of a larger tensor":
            whole = torch.zeros(3, 9)
            dist.reduce_scatter(whole[:, :8], rows)
            own = whole[:, :8]
        case "turned on one rank":
            dist.reduce_scatter_tensor(own, s if k == 0 else (b.t() @ a.t()).t())
        case "one rank skips":
            if k == 0:
                dist.reduce_scatter_tensor(own, s)
        case _:
            dist.reduce_scatter_tensor(own, s)
    y = F.silu(own)
    if how == "no gather":
        rec.result(y)
        return y, unseen(F.silu)(right)
    y = gather(y, 0)
    rec.result(y)
    return y, unseen(F.silu)(right)


for how in [
    "tensor",
    "list",
    "functional",
    "async",
    "async, used before wait",
    "async, written before wait",
    "in another order",
    "one rank gives them in another order",
    "max",
    "after the sum",
    "each alone",
    "columns of a larger tensor",
    "into columns of a larger tensor",
    "turned on one rank",
    "one rank skips",
    "no gather",
]:
    case(f"scattered/{how}", "sum-in-pieces", scattered_sum, how=how)


def scattered_and_gathered(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Both together are an `all_reduce`."""
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    own, parts = torch.empty(3, 8), [torch.empty(3, 8) for _ in range(2)]
    dist.reduce_scatter_tensor(own, a @ b)
    dist.all_gather(parts, own)
    if how == "gathered twice":
        dist.all_gather(parts, own)
    y = torch.cat(parts[::-1] if how == "in another order" else parts)
    rec.result(y)
    return y, unseen(torch.mm)(x, w)


for how in ["right", "gathered twice", "in another order"]:
    case(f"scattered and gathered/{how}", "product", scattered_and_gathered, how=how)


def rows_to_columns(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The system gathers the rows of a in an `all_gather`, and then each device goes on with its columns of it."""
    x = rand(1, 6, 4)
    right = unseen(torch.softmax)(unseen(torch.softmax)(x, 1), 0)
    a, start = piece(x, 0, k, 2)
    rec.input("x", a, start)
    a = a.softmax(1)
    parts = list(a.chunk(2, 1))
    if how != "of columns of a larger tensor":
        parts = [t.contiguous() for t in parts]
    if how == "in another order" or how == "one rank gives them in another order" and k == 1:
        parts = parts[::-1]
    got = [torch.empty(3, 2) for _ in range(2)]
    match how:
        case "tensor" | "async" | "async, used before wait" | "into columns of a larger tensor":
            out = torch.empty(6, 3)[:, :2] if how == "into columns of a larger tensor" else torch.empty(6, 2)
            work = dist.all_to_all_single(out, torch.cat(parts), async_op=how.startswith("async"))
            own = out * 1.0 if how == "async, used before wait" else out
            if work is not None:
                work.wait()
        case "functional":
            own = fc.all_to_all_single(torch.cat(parts), [3, 3], [3, 3], dist.group.WORLD)
        case "each alone":
            alone = [dist.new_group([r]) for r in range(2)]
            dist.all_to_all(got[:1], parts[k : k + 1], group=alone[k])
            own = torch.cat([got[0], got[0]])
        case "one rank skips":
            if k == 0:
                dist.all_to_all(got, parts)
            own = torch.cat(got)
        case "joined in another order":
            dist.all_to_all(got, parts)
            own = torch.cat(got[::-1])
        case "back and once more":
            for _ in range(3):
                dist.all_to_all(got, parts)
                parts = [t.clone() for t in got]
            own = torch.cat(got)
        case _:
            dist.all_to_all(got, parts)
            own = torch.cat(got)
    b = gather(own.softmax(0), 1)
    rec.result(b)
    return b, right


for how in [
    "list",
    "tensor",
    "functional",
    "async",
    "async, used before wait",
    "of columns of a larger tensor",
    "into columns of a larger tensor",
    "in another order",
    "one rank gives them in another order",
    "joined in another order",
    "each alone",
    "one rank skips",
    "back and once more",
]:
    case(f"rows to columns/{how}", "rows-to-columns", rows_to_columns, how=how)


# x·W, and something in a group of one rank, as with a mesh of 2 × 1 devices


def alone(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    (a, sa), (b, sb) = piece(x, 1, k, 2), piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    y = a @ b
    own = [dist.new_group([r]) for r in range(2)][k]
    got = torch.empty_like(y)
    match how:
        case "average":
            dist.all_reduce(y, dist.ReduceOp.AVG, group=own)
        case "functional":
            y = fc.all_reduce(y, "sum", own)
            y = fc.all_gather_tensor(y, 1, own)
        case "list":
            pieces = [got]
            dist.all_gather(pieces, y, group=own)
            y = torch.cat(pieces, 1)
        case "broadcast":
            dist.broadcast(y, k, group=own)
        case "all_to_all":
            dist.all_to_all_single(got, y, group=own)
            y = got
        case "reduce_scatter":
            dist.reduce_scatter_tensor(got, y, group=own)
            y = got
        case "columns":
            wide = torch.cat([y, y], 1)[:, :8]
            dist.all_reduce(wide, group=own)
            y = wide.contiguous()
        case "into columns":
            got = torch.zeros(6, 9)[:, :8]
            dist.all_to_all_single(got, y, group=own)
            y = got.contiguous()
        case "async":
            work = dist.all_reduce(y, group=own, async_op=True)
            work.wait()
    dist.all_reduce(y, group=own if how == "instead" else None)
    if how == "after":
        dist.all_reduce(y, group=own)
    rec.result(y)
    return y, x @ w


for how in [
    "average",
    "functional",
    "list",
    "broadcast",
    "all_to_all",
    "reduce_scatter",
    "columns",
    "into columns",
    "async",
    "after",
    "instead",
]:
    case(f"alone/{how}", "product", alone, how=how)


# the exact gelu of x·W over two devices, which is written with an error function


def exact_gelu(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    x, w = rand(1, 4, 6), rand(2, 6, 5)
    right = unseen(lambda: F.gelu(x @ w))()
    a, sa = piece(x, 1, k, 2)
    b, sb = piece(w, 0, k, 2)
    rec.input("x", a, sa)
    rec.input("w", b, sb)
    y = a @ b
    if how == "before the reduce":
        y = F.gelu(y)
    dist.all_reduce(y)
    match how:
        case "torch.erf":
            y = 0.5 * y * (1 + torch.erf(y / math.sqrt(2)))
        case "x.erf":
            y = y * (1 + (y * 0.5**0.5).erf()) / 2
        case "torch.special.erf":
            y = y * ((torch.special.erf(y / 2**0.5) + 1) * 0.5)
        case "erf of the negative":
            y = y * (1 - torch.erf(-y / math.sqrt(2))) * 0.5
        case "with tanh":
            y = F.gelu(y, approximate="tanh")
        case "without the root":
            y = y * (1 + torch.erf(y)) * 0.5
        case "silu":
            y = F.silu(y)
        case "right":
            y = F.gelu(y)
    rec.result(y)
    return y, right


for how in [
    "right",
    "torch.erf",
    "x.erf",
    "torch.special.erf",
    "erf of the negative",
    "with tanh",
    "without the root",
    "silu",
    "before the reduce",
]:
    case(f"exact gelu/{how}", "exact-gelu", exact_gelu, how=how)


HAD_BY_ALL = {
    "all have it",
    "functional",
    "another rank changes it before",
    "rank 0 changes it before",
    "the result once more",
    "the result, of one part",
    "each piece of the result",
}


def handed_out(rec: Recorder, k: int, how: str, devices: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Every device loads x in the system. Here rank 0 reads it, and hands it to the others."""
    x, w = rand(1, 6, 4), rand(2, 4, 8)
    right = unseen(F.silu)(unseen(torch.mm)(unseen(torch.softmax)(x, 1), w))
    all_have_it = how in HAD_BY_ALL
    has_it = k == 0 or all_have_it
    own = x.clone() if has_it else torch.zeros(6, 4)
    if has_it:
        rec.input("x", own, [0, 0])
    b, sb = piece(w, 1, k, devices)
    rec.input("w", b, sb)
    pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])] if devices == 4 else []
    match how:
        case "functional":
            own = fc.broadcast(own, 0, dist.group.WORLD)
        case "async":
            work = dist.broadcast(own, 0, async_op=True)
            if work is not None:
                work.wait()
        case "async, used before wait":
            work = dist.broadcast(own, 0, async_op=True)
            own = own * 1.0
            if work is not None:
                work.wait()
        case "from another rank":
            dist.broadcast(own, 1)
        case "another rank changes it before" | "rank 0 changes it before":
            if k == (0 if how == "rank 0 changes it before" else 1):
                own.mul_(2.0)
            dist.broadcast(own, 0)
        case "another rank changes it after":
            dist.broadcast(own, 0)
            if k == 1:
                own.mul_(2.0)
        case "another rank goes on with what it had":
            before = own.clone() if k == 1 else own
            dist.broadcast(own, 0)
            own = before
        case "one rank skips":
            if k == 0:
                dist.broadcast(own, 0)
        case "in pairs":
            dist.broadcast(own, 0 if k < 2 else 2, group=pairs[k // 2])
        case "to one pair, and then to the others":
            if k < 2:
                dist.broadcast(own, 0, group=pairs[0])
            other = [dist.new_group([0, 2]), dist.new_group([1, 3])][k % 2]
            dist.broadcast(own, k % 2, group=other)
        case "turned on one rank":
            t = own.t().contiguous().t() if k == 1 else own
            dist.broadcast(t, 0)
            own = t
        case "all have it" | "from rank 0":
            dist.broadcast(own, 0)
        case _:
            pass
    y = F.silu(own.softmax(1) @ b)
    match how:
        case "each piece of the result":
            pieces = [y if r == k else torch.empty(6, 4) for r in range(2)]
            for r in range(2):
                dist.broadcast(pieces[r], r)
            y = torch.cat(pieces, 1)
        case _:
            parts = [torch.empty_like(y) for _ in range(devices)]
            dist.all_gather(parts, y)
            y = torch.cat(parts, 1)
    if how == "the result once more":
        dist.broadcast(y, 1)
    if how == "the result, of one part" and k < 2:
        dist.broadcast(y, 0, group=pairs[0])
    rec.result(y)
    return y, right


for how in [
    "from rank 0",
    "all have it",
    "functional",
    "async",
    "async, used before wait",
    "from another rank",
    "another rank changes it before",
    "rank 0 changes it before",
    "another rank changes it after",
    "another rank goes on with what it had",
    "one rank skips",
    "turned on one rank",
    "the result once more",
    "each piece of the result",
]:
    case(f"handed out/{how}", "handed-out", handed_out, how=how)
for how in ["from rank 0", "in pairs", "to one pair, and then to the others", "the result, of one part"]:
    case(f"handed out to three/{how}", "handed-out-4", handed_out, 4, how=how, devices=4)


for how in [n.partition("/")[2] for n in CASES if n.startswith("rows to columns/")]:
    # the same programs, for a system that has the all_to_all
    case(f"exchanged/{how}", "exchanged", rows_to_columns, how=how)


def without_all_to_all(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The system has an `all_to_all`, and the run gets the columns in another way, or other columns."""
    x = rand(1, 6, 4)
    right = unseen(torch.softmax)(unseen(torch.softmax)(x, 1), 0)
    a, start = piece(x, 0, k, 2)
    rec.input("x", a, start)
    a = a.softmax(1)
    match how:
        case "among zeros":
            whole = torch.zeros(6, 4)
            whole[3 * k : 3 * k + 3] = a
            dist.all_reduce(whole)
            own = whole.chunk(2, 1)[k]
        case "columns of the other rank, joined in another order":
            got = [torch.empty(3, 2) for _ in range(2)]
            dist.all_to_all(got, [t.contiguous() for t in a.chunk(2, 1)][::-1])
            own = torch.cat(got)
        case "gathered, and the columns of the other rank":
            own = gather(a, 0).chunk(2, 1)[1 - k]
        case _:
            own = gather(a, 0).chunk(2, 1)[k]
    parts = [torch.empty(6, 2) for _ in range(2)]
    dist.all_gather(parts, own.softmax(0))
    b = torch.cat(parts[::-1] if how == "columns of the other rank, joined in another order" else parts, 1)
    rec.result(b)
    return b, right


for how in ["gathered", "gathered, and the columns of the other rank", "among zeros", "columns of the other rank, joined in another order"]:
    case(f"exchanged/{how}", "exchanged", without_all_to_all, how=how)


def padded_columns(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Three columns cannot be divided over two devices, so the system adds one with zeros."""
    x = rand(1, 6, 3)
    right = unseen(torch.softmax)(unseen(torch.softmax)(x, 1), 0)
    a, start = piece(x, 0, k, 2)
    rec.input("x", a, start)
    a = F.pad(a.softmax(1), (1, 0) if how == "zeros in front" else (0, 1))
    got = [torch.empty(3, 2) for _ in range(2)]
    dist.all_to_all(got, [t.contiguous() for t in a.chunk(2, 1)])
    b = gather(torch.cat(got).softmax(0), 1)[:, :3]
    rec.result(b)
    return b, right


for how in ["right", "zeros in front"]:
    case(f"exchanged with padding/{how}", "exchanged-pad", padded_columns, how=how)


def there_and_back(rec: Recorder, k: int, how: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Two nodes divide b, and the two chips of each exchange pieces of tok for pieces of h, and later back."""
    x = rand(1, 4, 6, 4)
    right = functools.reduce(lambda a, dim: unseen(torch.softmax)(a, dim), [2, 1, 2], x)
    node, chip = divmod(k, 2)
    chips = [dist.new_group([0, 1]), dist.new_group([2, 3])][node]
    nodes = [dist.new_group([0, 2]), dist.new_group([1, 3])][chip]
    a, start = piece(x, 0, node, 2)
    a, more = piece(a, 1, chip, 2)
    rec.input("x", a, [start[0], more[1], 0])

    def swap(a: torch.Tensor, frm: int, to: int, group: dist.ProcessGroup) -> torch.Tensor:
        parts = [t.contiguous() for t in a.chunk(2, to)]
        got = [torch.empty_like(parts[0]) for _ in parts]
        dist.all_to_all(got, parts, group=group)
        return torch.cat(got, frm)

    a = a.softmax(2)
    if how == "over the nodes":
        b = swap(a, 1, 2, nodes)
    else:
        b = swap(a, 1, 2, chips)
    b = b.softmax(1)
    if how == "with a gather back":
        parts = [torch.empty_like(b) for _ in range(2)]
        dist.all_gather(parts, b, group=chips)
        c = torch.cat(parts, 2)[:, 3 * chip : 3 * chip + 3]
    else:
        c = swap(b, 2, 1, chips)
    if how == "back in another order":
        c = c.flip(1)
    c = gather(gather(c.softmax(2), 1, chips), 0, nodes)
    rec.result(c)
    return c, right


for how in ["right", "with a gather back", "over the nodes", "back in another order"]:
    case(f"exchanged on two levels/{how}", "exchanged-4", there_and_back, 4, how=how)


HAD_BY_ALL = {
    "all have it",
    "functional",
    "another rank changes it before",
    "rank 0 changes it before",
    "the result once more",
    "the result, of one part",
    "each piece of the result",
}


def one_rank(rank: int, name: str, folder: str) -> None:
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    _, ranks, program = CASES[name]
    dist.init_process_group("gloo", init_method=f"file://{folder}/store", rank=rank, world_size=ranks, timeout=LIMIT)
    values = "stopped"
    try:
        with Recorder(folder, **OPENED.get(name, lambda _: {})(rank)) as rec:
            y, right = program(rec, rank)
        same = y.shape == right.shape and torch.allclose(y.double(), right.double(), rtol=1e-4, atol=1e-5)
        values = "right" if same else "wrong"
    except RuntimeError:
        pass
    Path(folder, f"values{rank}").write_text(values)
    # a group in which a rank gave up may wait for it at the end
    os._exit(0)


def run(name: str) -> tuple[str, list[str]]:
    """Whether the values were right, and the text of each rank."""
    ranks = CASES[name][1]
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(one_rank, (name, folder), nprocs=ranks)
        values = {Path(folder, f"values{k}").read_text() for k in range(ranks)}
        return "right" if values == {"right"} else "wrong", [Path(folder, f"rank{k}.rec").read_text() for k in range(ranks)]


def main(file: str, part: str = "") -> None:
    with open(file, "w", encoding="utf-8") as out:
        for name in (n for n in CASES if part in n):
            values, texts = run(name)
            out.write(f"=== {name} | {CASES[name][0]} | {values}\n{''.join(texts)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
