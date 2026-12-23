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
OPERANDS = {"a": "x0", "b": "x1", "cs": "x1", "sn": "x2", "c": "y"}
LETTERS = {"a": "x0", "b": "x1", "d": "x2", "c": "y"}  # in the names of the steps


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

    def add(name, kernel, instruction, dtype, constants, warps, loops, grid, needs, multiple=(), transposed=False, over=()):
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
            if instruction in ("rotate_half", "turn") and a["name"] == "N":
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
        for transposed in (False, True):
            shape = {"BM": 128, "BN": 128, "BK": 32, "BUF": 3, "W": 4, "TB": transposed}
            multiple = ("a", "b", "K", "sag", "sam", "sbg", "sbo") + (() if transposed else ("N",))
            needs = {"step x0 k": 1, "step x1 k" if transposed else "step x1 n": 1, "step y n": 1}
            add(
                f"matmul {t}{' transposed' if transposed else ''}",
                kernels.matmul_kernel,
                "matmul",
                t,
                shape,
                8,
                PRODUCT,
                [("m", 128), ("n", 128), ("g", 1)],
                needs,
                multiple,
                transposed,
            )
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
    for t in TYPES:
        for op in ("add", "mul"):
            add(
                f"{op} {t}",
                kernels.cells_kernel,
                op,
                t,
                {"OP": op, "BN": 1024},
                4,
                CELLS,
                [("n", 1024), ("m", 1), ("g", 1)],
                {"step y n": 1},
                over=(0, 1),
            )
        add(
            f"silu {t}",
            kernels.silu_kernel,
            "silu",
            t,
            {"BN": 1024},
            4,
            CELLS,
            [("n", 1024), ("m", 1), ("g", 1)],
            {"step y n": 1},
            over=(0,),
        )
        rows = {"step x0 n": 1, "step y n": 1}
        for op, kernel, axis in (
            ("rmsnorm", kernels.rmsnorm_kernel, "over"),
            ("softmax", kernels.softmax_kernel, "over"),
            ("rotate_half", kernels.rotate_half_kernel, "axis"),
        ):
            add(
                f"{op} {t}",
                kernel,
                op,
                t,
                {"BN": 512},
                4,
                {**CELLS, "n": f"attr {axis}"},
                [("m", 1), ("g", 1)],
                rows,
                over=() if op == "rotate_half" else (0,),
            )
        lines = {f"step {x} n": 1 for x in ("x0", "x1", "x2", "y")}
        add(f"turn {t}", kernels.turn_kernel, "turn", t, {"BN": 512}, 4, {**CELLS, "n": "attr axis"}, [("m", 1), ("g", 1)], lines)
    (given.folder / "kernels.json").write_text(json.dumps({"format": 1, "kernels": entries}, indent=2) + "\n")
    print(f"{len(entries)} kernels in {given.folder}")


if __name__ == "__main__":
    main()
