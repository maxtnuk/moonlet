"""`matmul`, and attention with its mask at once."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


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
    """C = A · B as in `matmul_kernel`, without tensor cores, which cannot multiply `f32` exactly. Any strides, any sizes."""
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
