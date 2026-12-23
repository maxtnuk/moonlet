"""Rows of a table that numbers in an operand choose."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def lookup_kernel(
    a, b, c, first, A, N, sag, saa, san, sbg, sbi, sbn, scg, sci, scn, ROWS: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr
):
    """c[g, i, n] = a[g, b[g, i, n] - first, n] if a has that row, of which it has `A`, and 0 if it does not. ROWS is as in `update_kernel`."""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    i = gl.program_id(1)
    g = gl.program_id(2)
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    if ROWS:
        r = gl.load(b + g * sbg + i * sbi) - first
    else:
        r = gl.load(b + g * sbg + i * sbi + n * sbn, mask=n < N, other=0) - first
    x = gl.load(a + g * sag + r * saa + n * san, mask=(n < N) & (r >= 0) & (r < A), other=0)
    gl.store(c + g * scg + i * sci + n * scn, x, mask=n < N)


@gluon.jit
def update_kernel(
    b, d, c, first, A, N, sbg, sbi, sbn, sdg, sdi, sdn, scg, sca, scn, ROWS: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr
):
    """c[g, b[g, i, n] - first, n] = d[g, i, n], if c has that row: it has `A` of them. The other cells of c stay.

    With ROWS, all n of a row have the same number, which is read once. Then Triton can write many cells at a time.
    """
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    i = gl.program_id(1)
    g = gl.program_id(2)
    n = gl.program_id(0) * BN + gl.arange(0, BN, l)
    if ROWS:
        r = gl.load(b + g * sbg + i * sbi) - first
        if (r >= 0) & (r < A):
            x = gl.load(d + g * sdg + i * sdi + n * sdn, mask=n < N, other=0)
            gl.store(c + g * scg + r * sca + n * scn, x, mask=n < N)
    else:
        r = gl.load(b + g * sbg + i * sbi + n * sbn, mask=n < N, other=0) - first
        ok = (n < N) & (r >= 0) & (r < A)
        x = gl.load(d + g * sdg + i * sdi + n * sdn, mask=ok, other=0)
        gl.store(c + g * scg + r * sca + n * scn, x, mask=ok)
