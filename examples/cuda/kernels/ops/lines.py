"""The cells of a line belong together: sums, the largest one, softmax, and pairs of halves."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language import PropagateNan


@gluon.jit
def rmsnorm_kernel(a, c, N, sag, sam, scg, scm, eps, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, n] = a[g, m, n] / sqrt(mean over n of a² + eps)"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    x0 = a + gl.program_id(1) * sag + gl.program_id(0) * sam
    y0 = c + gl.program_id(1) * scg + gl.program_id(0) * scm
    total = 0.0
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        x = gl.load(x0 + n, mask=n < N, other=0.0).to(gl.float32)
        total += gl.sum(x * x, axis=0)
    by = gl.rsqrt(total / N + eps)
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        x = gl.load(x0 + n, mask=n < N, other=0.0).to(gl.float32)
        gl.store(y0 + n, (x * by).to(c.dtype.element_ty), mask=n < N)


@gluon.jit
def sum_kernel(a, c, N, sag, sam, scg, scm, SQUARES: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m] = sum over n of a[g, m, n], or of a[g, m, n]²"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    x0 = a + gl.program_id(1) * sag + gl.program_id(0) * sam
    total = 0.0
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        x = gl.load(x0 + n, mask=n < N, other=0.0).to(gl.float32)
        if SQUARES:
            x = x * x
        total += gl.sum(x, axis=0)
    gl.store(c + gl.program_id(1) * scg + gl.program_id(0) * scm, total.to(c.dtype.element_ty))


@gluon.jit
def sum_whole_kernel(a, c, wrong, N, sag, sam, scg, scm, BITS: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m] = sum over n of a[g, m, n], whole numbers. `wrong` becomes 1 if one is outside of -2^BITS .. 2^BITS - 1.

    A cell is high * 2^32 + low. The two are summed apart, so no sum on the way is too large for 64 bits.
    """
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    x0 = a + gl.program_id(1) * sag + gl.program_id(0) * sam
    high = gl.to_tensor(0).to(gl.int64)
    low = gl.to_tensor(0).to(gl.int64)
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        x = gl.load(x0 + n, mask=n < N, other=0).to(gl.int64)
        high += gl.sum(x >> 32, axis=0)
        low += gl.sum(x & 0xFFFFFFFF, axis=0)
    high += low >> 32
    total = (high << 32) + (low & 0xFFFFFFFF)
    # what is below 2^63 has a high part below 2^31; only then is `total` the sum
    if (high >= 2147483648) | (high < -2147483648) | ((total >> BITS) > 0) | ((total >> BITS) < -1):
        gl.store(wrong, 1)
    gl.store(c + gl.program_id(1) * scg + gl.program_id(0) * scm, total.to(c.dtype.element_ty))


@gluon.jit
def larger(x, y, NAN: gl.constexpr = PropagateNan.ALL):
    """The larger number, for `reduce`: `gl.max` would drop a NaN."""
    return gl.maximum(x, y, propagate_nan=NAN)


@gluon.jit
def largest(x0, N, LEAST: gl.constexpr, BN: gl.constexpr, l: gl.constexpr):
    """The largest of N cells, and LEAST if there are none"""
    T: gl.constexpr = gl.float32 if x0.dtype.element_ty.is_floating() else x0.dtype.element_ty
    top = gl.to_tensor(LEAST).to(T)
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        top = larger(top, gl.reduce(gl.load(x0 + n, mask=n < N, other=LEAST).to(T), 0, larger))
    return top


@gluon.jit
def amax_kernel(a, c, N, sag, sam, scg, scm, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m] = the largest a[g, m, n] over n: NaN if one of them is, and -inf if there are none"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    top = largest(a + gl.program_id(1) * sag + gl.program_id(0) * sam, N, float("-inf"), BN, l)
    gl.store(c + gl.program_id(1) * scg + gl.program_id(0) * scm, top.to(c.dtype.element_ty))


@gluon.jit
def amax_whole_kernel(a, c, wrong, N, sag, sam, scg, scm, LEAST: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr):
    """As in `amax_kernel`, for whole numbers, of which LEAST is the least one. They have no -inf, so `wrong` becomes 1 if there are no cells."""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    top = largest(a + gl.program_id(1) * sag + gl.program_id(0) * sam, N, LEAST, BN, l)
    if N == 0:
        gl.store(wrong, 1)
    gl.store(c + gl.program_id(1) * scg + gl.program_id(0) * scm, top)


@gluon.jit
def softmax_kernel(a, c, N, sag, sam, scg, scm, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, n] = exp(a[g, m, n]) / sum over n of exp(a), without overflow"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    x0 = a + gl.program_id(1) * sag + gl.program_id(0) * sam
    y0 = c + gl.program_id(1) * scg + gl.program_id(0) * scm
    top = float("-inf")
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        top = gl.maximum(top, gl.max(gl.load(x0 + n, mask=n < N, other=float("-inf")).to(gl.float32), axis=0))
    total = 0.0
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        total += gl.sum(gl.exp(gl.load(x0 + n, mask=n < N, other=float("-inf")).to(gl.float32) - top), axis=0)
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        x = gl.load(x0 + n, mask=n < N, other=0.0).to(gl.float32)
        gl.store(y0 + n, (gl.exp(x - top) / total).to(c.dtype.element_ty), mask=n < N)


@gluon.jit
def rotate_half_kernel(a, c, N, sag, sam, scg, scm, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, :] = concat(-a[g, m, N/2:], a[g, m, :N/2])"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    x0 = a + gl.program_id(1) * sag + gl.program_id(0) * sam
    y0 = c + gl.program_id(1) * scg + gl.program_id(0) * scm
    h = N // 2
    for n0 in range(0, h, BN):
        n = n0 + gl.arange(0, BN, l)
        gl.store(y0 + n, -gl.load(x0 + h + n, mask=n < h, other=0.0), mask=n < h)
        gl.store(y0 + h + n, gl.load(x0 + n, mask=n < h, other=0.0), mask=n < h)


@gluon.jit
def turn_kernel(a, cs, sn, c, N, sag, sam, sbg, sbm, sdg, sdm, scg, scm, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, :] = a * cos + rotate_half(a) * sin, all [g, m, :]. Not an instruction of Moonlet: a program defines it with an `op` line."""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    m, g = gl.program_id(0), gl.program_id(1)
    x0, y0 = a + g * sag + m * sam, c + g * scg + m * scm
    c0, s0 = cs + g * sbg + m * sbm, sn + g * sdg + m * sdm
    h = N // 2
    for n0 in range(0, N, BN):
        n = n0 + gl.arange(0, BN, l)
        ok = n < N
        low = n < h
        x = gl.load(x0 + n, mask=ok, other=0.0).to(gl.float32)
        other = gl.load(x0 + gl.where(low, n + h, n - h), mask=ok, other=0.0).to(gl.float32)
        z = x * gl.load(c0 + n, mask=ok, other=0.0).to(gl.float32) + gl.where(low, -other, other) * gl.load(s0 + n, mask=ok, other=0.0).to(
            gl.float32
        )
        gl.store(y0 + n, z.to(c.dtype.element_ty), mask=ok)
