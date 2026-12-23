"""Kernels in Gluon for GPUs that have `mma_v2` (Ampere, Ada). `build.py` compiles them ahead of time.

The loops have the names of README.md: `g`, `m`, `n`, `k`. A stride `sam` is how many cells further the next one along `m` is in `a`,
and 0 repeats a cell. Everything is computed in `f32` and rounded once, when it is stored.

| module | what one start of a kernel works on |
|---|---|
| `products` | a tile of a matrix |
| `cells` | cells at the same place |
| `lines` | whole lines |
| `topk` | whole lines too |
| `rows` | rows that an operand names |
"""
