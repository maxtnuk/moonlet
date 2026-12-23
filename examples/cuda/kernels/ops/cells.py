"""Each cell of the result is made of the cells at the same place in the operands."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def number(x, c):
    """The cells as the kernel computes with them: whole numbers stay what they are if the result, at `c`, has whole numbers."""
    if c.dtype.element_ty.is_int():
        return x
    else:
        return x.to(gl.float32)


@gluon.jit
def of_two(x, y, OP: gl.constexpr, NAN: gl.constexpr):
    """`NAN` says that a NaN stays one: otherwise the GPU gives the other number."""
    if OP == "add":
        return x + y
    elif OP == "sub":
        return x - y
    elif OP == "div":
        return x / y
    elif OP == "maximum":
        return gl.maximum(x, y, propagate_nan=NAN)
    elif OP == "minimum":
        return gl.minimum(x, y, propagate_nan=NAN)
    else:
        gl.static_assert(OP == "mul")
        return x * y


@gluon.jit
def cells_kernel(a, b, c, N, sag, sam, san, sbg, sbm, sbn, scg, scm, OP: gl.constexpr, NAN: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, n] = a[g, m, n] op b[g, m, n], cell by cell."""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    m = gl.program_id(1)
    g = gl.program_id(2)
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    x = number(gl.load(a + g * sag + m * sam + n * san, mask=n < N, other=0), c)
    y = number(gl.load(b + g * sbg + m * sbm + n * sbn, mask=n < N, other=0), c)
    z = of_two(x, y, OP, NAN)
    gl.store(c + g * scg + m * scm + n, z.to(c.dtype.element_ty), mask=n < N)


@gluon.jit
def tile_kernel(a, b, c, M, N, sag, sam, sbg, sbm, scg, scm, OP: gl.constexpr, NAN: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr):
    """The same as `cells_kernel` for short lines: a program computes `BM` of them."""
    l: gl.constexpr = gl.BlockedLayout([1, BN // 8], [BM // num_warps, 8], [num_warps, 1], [1, 0])
    m = gl.program_id(1) * BM + gl.arange(0, BM, gl.SliceLayout(1, l))
    n = gl.program_id(0) * BN + gl.arange(0, BN, gl.SliceLayout(0, l))
    g = gl.program_id(2)
    ok = (m < M)[:, None] & (n < N)[None, :]
    x = gl.load(a + g * sag + m[:, None] * sam + n[None, :], mask=ok, other=0.0).to(gl.float32)
    y = gl.load(b + g * sbg + m[:, None] * sbm + n[None, :], mask=ok, other=0.0).to(gl.float32)
    z = of_two(x, y, OP, NAN)
    gl.store(c + g * scg + m[:, None] * scm + n[None, :], z.to(c.dtype.element_ty), mask=ok)


@gluon.jit
def each_kernel(a, c, by, N, sag, sam, san, scg, scm, OP: gl.constexpr, NAN: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, n] = OP of a[g, m, n], cell by cell. `by` is the number on the line, if it has one."""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    m = gl.program_id(1)
    g = gl.program_id(2)
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    x = number(gl.load(a + g * sag + m * sam + n * san, mask=n < N, other=0), c)
    if OP == "silu":
        z = x / (1.0 + gl.exp(-x))
    elif OP == "exp":
        z = gl.exp(x)
    elif OP == "log":
        z = gl.log(x)
    elif OP == "cos":
        z = gl.cos(x)
    elif OP == "sin":
        z = gl.sin(x)
    elif OP == "scale":
        z = x * by
    elif OP == "offset":
        z = x + by
    elif OP == "clamp_min":
        z = gl.maximum(x, by, propagate_nan=NAN)
    elif OP == "clamp_max":
        z = gl.minimum(x, by, propagate_nan=NAN)
    elif OP == "sqrt":
        z = gl.sqrt_rn(x)  # `sqrt` is only near the root
    else:
        gl.static_assert(OP == "convert")
        z = x
    gl.store(c + g * scg + m * scm + n, z.to(c.dtype.element_ty), mask=n < N)


@gluon.jit
def causal_kernel(
    a, p, t, c, N, sag, sam, san, sbg, sbm, sbn, sdg, sdm, sdn, scg, scm, FILL: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr
):
    """c[g, m, n] = a[g, m, n] where t[g, m, n] <= p[g, m, n], and -inf or 0 elsewhere"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    m = gl.program_id(1)
    g = gl.program_id(2)
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    x = gl.load(a + g * sag + m * sam + n * san, mask=n < N, other=0)
    at = gl.load(p + g * sbg + m * sbm + n * sbn, mask=n < N, other=0)
    seen = gl.load(t + g * sdg + m * sdm + n * sdn, mask=n < N, other=0) <= at
    if FILL == "inf":
        z = gl.where(seen, x, float("-inf"))
    else:
        z = gl.where(seen, x, 0)
    gl.store(c + g * scg + m * scm + n, z.to(c.dtype.element_ty), mask=n < N)


@gluon.jit
def position_kernel(c, first, N, scn, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[n] = first + n"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    gl.store(c + n * scn, first + n, mask=n < N)


@gluon.jit
def rmsnorm_apply_kernel(a, b, c, count, eps, N, sag, sam, san, sbg, sbm, sbn, scg, scm, BN: gl.constexpr, num_warps: gl.constexpr):
    """c[g, m, n] = a[g, m, n] / sqrt(b[g, m, n] / count + eps), where b has the sums of squares of whole lines of `count` cells"""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    m = gl.program_id(1)
    g = gl.program_id(2)
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    x = gl.load(a + g * sag + m * sam + n * san, mask=n < N, other=0.0).to(gl.float32)
    # other=1, so that nothing is divided by 0
    squares = gl.load(b + g * sbg + m * sbm + n * sbn, mask=n < N, other=1.0).to(gl.float32)
    gl.store(c + g * scg + m * scm + n, (x * gl.rsqrt(squares / count + eps)).to(c.dtype.element_ty), mask=n < N)
