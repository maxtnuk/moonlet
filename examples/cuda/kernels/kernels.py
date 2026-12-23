"""Kernels in Gluon for GPUs that have `mma_v2` (Ampere, Ada). `build.py` compiles them ahead of time.

The loops have the names of README.md: `g`, `m`, `n`, `k`. A stride `sam` is how many cells further the next one along `m` is in `a`,
and 0 repeats a cell. Everything is computed in `f32` and rounded once, when it is stored.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.language import PropagateNan


@gluon.jit
def load_ab(i, a_smem, b_smem, a_ptrs, b_ptrs, sbk, k_col, k_row, am, bm, K, BK: gl.constexpr, BUF: gl.constexpr, TB: gl.constexpr):
    ka = i * BK + k_col
    cp.async_load(a_smem.index(i % BUF), a_ptrs + ka[None, :], mask=am & (ka < K)[None, :])
    if TB:  # B is {n, k}, and its k are neighbours
        cp.async_load(b_smem.index(i % BUF), b_ptrs + ka[None, :], mask=bm & (ka < K)[None, :])
    else:  # B is {k, n}, and its n are neighbours
        kb = i * BK + k_row
        cp.async_load(b_smem.index(i % BUF), b_ptrs + kb[:, None] * sbk, mask=bm & (kb < K)[:, None])
    cp.commit_group()


@gluon.jit
def matmul_kernel(
    a,
    b,
    c,
    M,
    N,
    K,
    sag,
    sam,
    sbg,
    sbo,
    scg,
    scm,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    BUF: gl.constexpr,
    W: gl.constexpr,
    TB: gl.constexpr,
    num_warps: gl.constexpr,
):
    """C[g, m, n] = sum over k of A[g, m, k] · B[g, k, n], or B[g, n, k] with TB. `sbo` is the stride of the axis of B that is not dense.

    16 bytes at a time are copied to shared memory while the block before is multiplied, so K, N and all strides have to be
    multiples of 16.
    """
    dt: gl.constexpr = a.dtype.element_ty
    kw: gl.constexpr = 32 // dt.primitive_bitwidth
    acc_l: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[W, num_warps // W], instr_shape=[16, 8])
    lhs_l: gl.constexpr = gl.DotOperandLayout(parent=acc_l, operand_index=0, k_width=kw)
    rhs_l: gl.constexpr = gl.DotOperandLayout(parent=acc_l, operand_index=1, k_width=kw)
    row: gl.constexpr = gl.BlockedLayout([1, 4 * kw], [4, 8], [num_warps, 1], [1, 0])
    sm: gl.constexpr = gl.SwizzledSharedLayout(vec=4 * kw, per_phase=1, max_phase=8, order=[1, 0])
    a_smem = gl.allocate_shared_memory(dt, [BUF, BM, BK], sm)
    if TB:
        b_smem = gl.allocate_shared_memory(dt, [BUF, BN, BK], sm)
    else:
        b_smem = gl.allocate_shared_memory(dt, [BUF, BK, BN], sm)

    m0 = gl.program_id(0) * BM
    n0 = gl.program_id(1) * BN
    g = gl.program_id(2)
    rows = m0 + gl.arange(0, BM, gl.SliceLayout(1, row))
    k_col = gl.arange(0, BK, gl.SliceLayout(0, row))
    k_row = gl.arange(0, BK, gl.SliceLayout(1, row))
    a_ptrs = a + g * sag + rows[:, None] * sam
    am = (rows < M)[:, None]
    if TB:
        cols = n0 + gl.arange(0, BN, gl.SliceLayout(1, row))
        b_ptrs = b + g * sbg + cols[:, None] * sbo
        bm = (cols < N)[:, None]
    else:
        cols = n0 + gl.arange(0, BN, gl.SliceLayout(0, row))
        b_ptrs = b + g * sbg + cols[None, :]
        bm = (cols < N)[None, :]

    acc = gl.zeros([BM, BN], gl.float32, acc_l)
    for i in gl.static_range(BUF - 1):
        load_ab(i, a_smem, b_smem, a_ptrs, b_ptrs, sbo, k_col, k_row, am, bm, K, BK, BUF, TB)
    for i in range(gl.cdiv(K, BK)):
        cp.wait_group(BUF - 2)
        x = a_smem.index(i % BUF).load(lhs_l)
        if TB:
            y = b_smem.index(i % BUF).permute((1, 0)).load(rhs_l)
        else:
            y = b_smem.index(i % BUF).load(rhs_l)
        acc = mma_v2(x, y, acc)
        load_ab(i + BUF - 1, a_smem, b_smem, a_ptrs, b_ptrs, sbo, k_col, k_row, am, bm, K, BK, BUF, TB)

    r = m0 + gl.arange(0, BM, gl.SliceLayout(1, acc_l))
    s = n0 + gl.arange(0, BN, gl.SliceLayout(0, acc_l))
    gl.store(c + g * scg + r[:, None] * scm + s[None, :], acc.to(c.dtype.element_ty), mask=(r < M)[:, None] & (s < N)[None, :])


@gluon.jit
def matmul_f32_kernel(
    a, b, c, M, N, K, sag, sam, sak, sbg, sbk, sbn, scg, scm, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, num_warps: gl.constexpr
):
    """The same without tensor cores, which cannot multiply `f32` exactly. Any strides, any sizes."""
    l: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [num_warps, 1], [1, 0])
    lhs_l: gl.constexpr = gl.DotOperandLayout(parent=l, operand_index=0, k_width=0)
    rhs_l: gl.constexpr = gl.DotOperandLayout(parent=l, operand_index=1, k_width=0)
    g = gl.program_id(2)
    m = gl.program_id(0) * BM + gl.arange(0, BM, gl.SliceLayout(1, l))
    n = gl.program_id(1) * BN + gl.arange(0, BN, gl.SliceLayout(0, l))
    acc = gl.zeros([BM, BN], gl.float32, l)
    for k0 in range(0, K, BK):
        kc = k0 + gl.arange(0, BK, gl.SliceLayout(0, l))
        kr = k0 + gl.arange(0, BK, gl.SliceLayout(1, l))
        x = gl.load(a + g * sag + m[:, None] * sam + kc[None, :] * sak, mask=(m < M)[:, None] & (kc < K)[None, :], other=0.0)
        y = gl.load(b + g * sbg + kr[:, None] * sbk + n[None, :] * sbn, mask=(kr < K)[:, None] & (n < N)[None, :], other=0.0)
        acc = gl.dot_fma(gl.convert_layout(x, lhs_l), gl.convert_layout(y, rhs_l), acc)
    gl.store(c + g * scg + m[:, None] * scm + n[None, :], acc, mask=(m < M)[:, None] & (n < N)[None, :])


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
    """For `reduce`. `gl.max` drops a NaN."""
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
    """The same for whole numbers, of which LEAST is the least one. They have no -inf, so `wrong` becomes 1 if there are no cells."""
    l: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    top = largest(a + gl.program_id(1) * sag + gl.program_id(0) * sam, N, LEAST, BN, l)
    if N == 0:
        gl.store(wrong, 1)
    gl.store(c + gl.program_id(1) * scg + gl.program_id(0) * scm, top)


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


@gluon.jit
def causal_attention_kernel(
    q,
    k,
    v,
    o,
    M,
    K,
    sqg,
    sqm,
    skg,
    skk,
    svg,
    svk,
    sog,
    som,
    BM: gl.constexpr,
    BN: gl.constexpr,
    D: gl.constexpr,
    BUF: gl.constexpr,
    num_warps: gl.constexpr,
):
    """o[g, m, :] = softmax over k of (q[g, m, :] · k[g, k, :]), only for k <= m, · v[g, k, :]. Not an instruction of Moonlet.

    The scores never leave the chip. After FlashAttention (Dao et al., 2022), for mma_v2.
    """
    dt: gl.constexpr = q.dtype.element_ty
    kw: gl.constexpr = 32 // dt.primitive_bitwidth
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 8])
    lhs: gl.constexpr = gl.DotOperandLayout(parent=mma, operand_index=0, k_width=kw)
    rhs: gl.constexpr = gl.DotOperandLayout(parent=mma, operand_index=1, k_width=kw)
    row: gl.constexpr = gl.BlockedLayout([1, 4 * kw], [4, 8], [num_warps, 1], [1, 0])
    sm: gl.constexpr = gl.SwizzledSharedLayout(vec=4 * kw, per_phase=1, max_phase=8, order=[1, 0])
    m0 = gl.program_id(0) * BM
    g = gl.program_id(1)
    d = gl.arange(0, D, gl.SliceLayout(0, row))
    qr = m0 + gl.arange(0, BM, gl.SliceLayout(1, row))
    kr = gl.arange(0, BN, gl.SliceLayout(1, row))
    x = gl.convert_layout(gl.load(q + g * sqg + qr[:, None] * sqm + d[None, :], mask=(qr < M)[:, None], other=0.0), lhs)
    k_smem = gl.allocate_shared_memory(dt, [BUF, BN, D], sm)
    v_smem = gl.allocate_shared_memory(dt, [BUF, BN, D], sm)
    k0 = k + g * skg + kr[:, None] * skk + d[None, :]
    v0 = v + g * svg + kr[:, None] * svk + d[None, :]
    top = gl.full([BM], float("-inf"), gl.float32, gl.SliceLayout(1, mma))
    total = gl.zeros([BM], gl.float32, gl.SliceLayout(1, mma))
    acc = gl.zeros([BM, D], gl.float32, mma)
    mr = m0 + gl.arange(0, BM, gl.SliceLayout(1, mma))
    nc = gl.arange(0, BN, gl.SliceLayout(0, mma))
    blocks = gl.cdiv(gl.minimum(m0 + BM, K), BN)
    for i in gl.static_range(BUF - 1):
        ok = ((i * BN + kr < K) & (i < blocks))[:, None]
        cp.async_load(k_smem.index(i), k0 + i * BN * skk, mask=ok)
        cp.async_load(v_smem.index(i), v0 + i * BN * svk, mask=ok)
        cp.commit_group()
    for i in range(blocks):
        cp.wait_group(BUF - 2)
        s = mma_v2(x, k_smem.index(i % BUF).permute((1, 0)).load(rhs), gl.zeros([BM, BN], gl.float32, mma))
        n = i * BN + nc
        s = gl.where((n[None, :] <= mr[:, None]) & (n < K)[None, :], s, float("-inf"))
        new = gl.maximum(top, gl.max(s, axis=1))
        old = gl.exp(top - new)
        p = gl.exp(s - new[:, None])
        total = total * old + gl.sum(p, axis=1)
        acc = mma_v2(gl.convert_layout(p.to(dt), lhs), v_smem.index(i % BUF).load(rhs), acc * old[:, None])
        top = new
        j = i + BUF - 1
        ok = ((j * BN + kr < K) & (j < blocks))[:, None]
        cp.async_load(k_smem.index(j % BUF), k0 + j * BN * skk, mask=ok)
        cp.async_load(v_smem.index(j % BUF), v0 + j * BN * svk, mask=ok)
        cp.commit_group()
    dc = gl.arange(0, D, gl.SliceLayout(0, mma))
    gl.store(o + g * sog + mr[:, None] * som + dc[None, :], (acc / total[:, None]).to(dt), mask=(mr < M)[:, None])
