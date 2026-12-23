"""Compiles the kernels to files and describes them in `kernels.json`. It needs Triton 3.9, but neither a GPU nor the CUDA toolkit.

python build.py <folder> [--arch 89]
"""

import argparse
import json
import pathlib

import triton
from triton.backends.compiler import GPUTarget

import kernels

TYPES = {"bf16": "bf16", "f16": "fp16", "f32": "fp32"}
PRODUCT = {"m": "in x0 y", "n": "in x1 y", "k": "in x0 x1", "g": "rest"}
CELLS = {"n": "rest", "m": "rest", "g": "rest"}
OPERANDS = {"a": "x0", "b": "x1", "cs": "x1", "sn": "x2", "c": "y", "q": "x0", "k": "x1", "v": "x2", "o": "y"}
LETTERS = {"a": "x0", "b": "x1", "d": "x2", "c": "y", "q": "x0", "k": "x1", "v": "x2", "o": "y"}  # in the names of the steps


def value(arg: str, transposed: bool) -> str:
    """Where the device finds an argument, in the words of README.md."""
    if arg in OPERANDS:
        return OPERANDS[arg]
    if len(arg) == 1:
        return f"size {arg.lower()}"
    if arg == "eps":
        return "attr eps"
    operand, loop = LETTERS[arg[1]], arg[2]
    if loop == "o":
        loop = "n" if transposed else "k"
    return f"step {operand} {loop}"


def kernel_args(kernel, constants: dict, but: tuple) -> tuple:
    """The arguments that are left when some are constants."""
    kernel.create_binder()
    return tuple(n for n in kernel.arg_names if n not in constants and n not in but and n != "num_warps")


def compiled(kernel, dtype: str, constants: dict, warps: int, multiple: tuple, arch: int):
    """The result of the compiler, and the names of the arguments that are left."""
    kernel.create_binder()
    types = {**dict.fromkeys(OPERANDS, f"*{TYPES[dtype]}"), "eps": "fp32", **dict.fromkeys(constants, "constexpr")}
    signature = {n: types.get(n, "i32") for n in kernel.arg_names}
    attrs = {(kernel.arg_names.index(n),): [["tt.divisibility", 16]] for n in multiple}
    source = kernel.ASTSource(fn=kernel, constexprs=constants, signature=signature, attrs=attrs)
    target = GPUTarget("cuda", arch, 32)
    options = triton.compiler.make_backend(target).parse_options({"num_warps": warps}).__dict__
    return triton.compile(source, target=target, options=options), [n for n in kernel.arg_names if n not in constants]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--arch", type=int, default=89)
    given = parser.parse_args()
    given.folder.mkdir(parents=True, exist_ok=True)
    entries = []

    def add(name, kernel, instruction, dtype, constants, warps, loops, grid, needs, aligned=False, transposed=False, over=()):
        # Triton makes one access of many only if it knows that addresses, steps and sizes are multiples of 16. `M` changes no address
        multiple = aligned if isinstance(aligned, tuple) else kernel_args(kernel, constants, but=("M", "eps")) if aligned else ()
        c, args = compiled(kernel, dtype, {**constants, "num_warps": warps}, warps, multiple, given.arch)
        assert not getattr(c.metadata, "global_scratch_size", 0), f"{name} needs scratch memory"
        file = f"{name.replace(' ', '_')}.cubin"
        (given.folder / file).write_bytes(c.asm["cubin"])
        said = [
            {"name": a, "type": "ptr" if a in OPERANDS else "f32" if a == "eps" else "i32", "value": value(a, transposed)} for a in args
        ]
        for a in said:
            if a["name"] in multiple:
                a["multiple"] = 16
            if instruction in ("rotate_half", "turn") and a["name"] == "N" and not aligned:
                a["multiple"] = 2  # not a hint: the kernel does not know what to do with an odd one
        said += [{"name": n, "type": "ptr", "value": "null"} for n in ("global_scratch", "profile_scratch")]
        entries.append(
            {
                "name": name,
                "file": file,
                "entry": c.metadata.name,
                "arch": given.arch,
                "instruction": instruction,
                "types": {OPERANDS[a]: dtype for a in args if a in OPERANDS},
                "loops": loops,
                **({"zeros": "k"} if transposed else {}),
                "args": said,
                "needs": needs,
                "grid": [{"loop": loop, "by": by} for loop, by in grid],
                "block": [32 * warps, 1, 1],
                "warps": warps,
                "shared": c.metadata.shared,
                "over": list(over),
            }
        )

    for t in ("bf16", "f16"):
        most = ("a", "b", "K", "sag", "sam", "sbg", "sbo")
        for name, transposed, aligned in (("", False, True), (" transposed", True, True), (" any size", True, most)):
            shape = {"BM": 64, "BN": 64, "BK": 32, "BUF": 3, "W": 2, "TB": transposed}
            needs = {"step x0 k": 1, "step x1 k" if transposed else "step x1 n": 1, "step y n": 1}
            grid = [("m", 64), ("n", 64), ("g", 1)]
            add(f"matmul {t}{name}", kernels.matmul_kernel, "matmul", t, shape, 4, PRODUCT, grid, needs, aligned, transposed)
        # a program defines it: op causal_attention q{*, tok, d}, k{*, past, d}, v{*, past, d} → {*, tok, d} whole tok, whole past, whole d
        loops = {"m": "in x0 y", "k": "in x1 x2", "d": "attr d", "g": "rest"}
        needs = {"size d": 64, **{f"step {x} d": 1 for x in ("x0", "x1", "x2", "y")}}
        sizes, grid = {"BM": 128, "BN": 64, "D": 64, "BUF": 2}, [("m", 128), ("g", 1)]
        steps = ("q", "k", "v", "o", "sqg", "sqm", "skg", "skk", "svg", "svk", "sog", "som")
        add(f"causal attention {t}", kernels.causal_attention_kernel, "causal_attention", t, sizes, 4, loops, grid, needs, steps)
    add(
        "matmul f32",
        kernels.matmul_f32_kernel,
        "matmul",
        "f32",
        {"BM": 64, "BN": 32, "BK": 32},
        4,
        PRODUCT,
        [("m", 64), ("n", 32), ("g", 1)],
        {"step y n": 1},
    )
    # the device takes the first kernel that fits, so the one for everything is the last
    cells, line = [("n", 1024), ("m", 1), ("g", 1)], {"step x0 n": 1, "step y n": 1}
    for t in TYPES:
        for op in ("add", "mul"):
            dense = {**line, "step x1 n": 1}
            tile, long = {"OP": op, "BM": 16, "BN": 64}, {"OP": op, "BN": 1024}
            short = kernel_args(kernels.tile_kernel, tile, but=())  # `M` too: with fewer lines it would be slow
            add(f"{op} {t} tiles", kernels.tile_kernel, op, t, tile, 4, CELLS, [("n", 64), ("m", 16), ("g", 1)], dense, short, over=(0, 1))
            add(f"{op} {t} lines", kernels.cells_kernel, op, t, {**long, "san": 1, "sbn": 1}, 4, CELLS, cells, dense, True, over=(0, 1))
            add(f"{op} {t}", kernels.cells_kernel, op, t, long, 4, CELLS, cells, {"step y n": 1}, over=(0, 1))
        add(f"silu {t} lines", kernels.silu_kernel, "silu", t, {"BN": 1024, "san": 1}, 4, CELLS, cells, line, True, over=(0,))
        add(f"silu {t}", kernels.silu_kernel, "silu", t, {"BN": 1024}, 4, CELLS, cells, {"step y n": 1}, over=(0,))
        for op, kernel, axis, needs, over in (
            ("rmsnorm", kernels.rmsnorm_kernel, "over", line, (0,)),
            ("softmax", kernels.softmax_kernel, "over", line, (0,)),
            ("rotate_half", kernels.rotate_half_kernel, "axis", line, ()),
            ("turn", kernels.turn_kernel, "axis", {**line, "step x1 n": 1, "step x2 n": 1}, ()),
        ):
            for name, aligned in ((" lines", True), ("", False)):
                loops, grid = {**CELLS, "n": f"attr {axis}"}, [("m", 1), ("g", 1)]
                add(f"{op} {t}{name}", kernel, op, t, {"BN": 512}, 4, loops, grid, needs, aligned, over=over)
    (given.folder / "kernels.json").write_text(json.dumps({"format": 1, "kernels": entries}, indent=2) + "\n")
    print(f"{len(entries)} kernels in {given.folder}")


if __name__ == "__main__":
    main()
