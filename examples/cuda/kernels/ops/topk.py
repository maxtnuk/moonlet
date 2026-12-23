"""The largest cells of a line, and where they are."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def order_of(x, INF: gl.constexpr):
    """A whole number for each cell that is larger where the cell is: NaN above all others, and 0 above -0. INF has the bits of infinity,
    and is 0 for whole numbers, which stay as they are."""
    if INF != 0:
        BITS: gl.constexpr = gl.int32 if INF > 0xFFFF else gl.int16
        SIZE: gl.constexpr = 0x7FFFFFFF if INF > 0xFFFF else 0x7FFF
        x = x.to(BITS, bitcast=True).to(gl.int32)
        # the bits of a negative number are larger the further it is from 0
        x = gl.where((x & SIZE) > INF, 0x7FFFFFFF, gl.where(x < 0, x ^ 0x7FFFFFFF, x))
    return x


@gluon.jit
def cell_of(k, T: gl.constexpr, INF: gl.constexpr):
    """The cell for which `order_of` gives this number"""
    if INF != 0:
        BITS: gl.constexpr = gl.int32 if INF > 0xFFFF else gl.int16
        NAN: gl.constexpr = 0x7FC00000 if INF > 0xFFFF else 0x7FFF
        k = gl.where(k == 0x7FFFFFFF, NAN, gl.where(k < 0, k ^ 0x7FFFFFFF, k)).to(BITS).to(T, bitcast=True)
    return k


@gluon.jit
def next_largest(k, n, ok, top, at, LEAST: gl.constexpr):
    """The largest of the numbers `k` that come after (top, at), and the first `n` that has it. The order is that of `topk`."""
    after = ok & ((k < top) | ((k == top) & (n > at)))
    most = gl.max(gl.where(after, k, LEAST), axis=0)
    return most, gl.min(gl.where(after & (k == most), n, 0x7FFFFFFF), axis=0)


@gluon.jit
def topk_kernel(
    a, c, e, N, K, sag, sam, scg, scm, sck, seg, sem, sek, INF: gl.constexpr, LEAST: gl.constexpr, BN: gl.constexpr, num_warps: gl.constexpr
):
    """c[g, m, k] = the k-th largest a[g, m, n] over n, and e[g, m, k] = its n. K is not more than N.

    Every k looks at the whole line again. A line of up to BN cells stays in registers, a longer one is read K times.
    INF is as in `order_of`, and LEAST is the least number that it gives.
    """
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    x0 = a + gl.program_id(1) * sag + gl.program_id(0) * sam
    y0 = c + gl.program_id(1) * scg + gl.program_id(0) * scm
    z0 = e + gl.program_id(1) * seg + gl.program_id(0) * sem
    # before the first of all: the largest number there is, at no cell
    top = gl.to_tensor(-LEAST - 1).to(gl.int64 if a.dtype.element_ty == gl.int64 else gl.int32)
    at = gl.to_tensor(-1)
    n = gl.arange(0, BN, l)
    if N <= BN:
        x = order_of(gl.load(x0 + n, mask=n < N, other=0), INF)
        for k in range(K):
            top, at = next_largest(x, n, n < N, top, at, LEAST)
            gl.store(y0 + k * sck, cell_of(top, c.dtype.element_ty, INF))
            gl.store(z0 + k * sek, at)
    else:
        for k in range(K):
            most, first = gl.to_tensor(LEAST).to(top.dtype), gl.to_tensor(0x7FFFFFFF)
            for n0 in range(0, N, BN):
                x = order_of(gl.load(x0 + n0 + n, mask=n0 + n < N, other=0), INF)
                here, where = next_largest(x, n0 + n, n0 + n < N, top, at, LEAST)
                better = (here > most) | ((here == most) & (where < first))
                most, first = gl.where(better, here, most), gl.where(better, where, first)
            top, at = most, first
            gl.store(y0 + k * sck, cell_of(top, c.dtype.element_ty, INF))
            gl.store(z0 + k * sek, at)
