"""Compiles the kernels to files and describes them in `kernels.json`. It needs Triton 3.9, but neither a GPU nor the CUDA toolkit.

python build.py <folder> [--arch 89]
"""

import argparse
import json
import pathlib
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import triton
from triton.backends.compiler import GPUTarget
from triton.language import PropagateNan
from triton.runtime import driver

from ops import cells, lines, products, rows, topk

TYPES = {"bf16": "bf16", "f16": "fp16", "f32": "fp32"}
WHOLE = {"i32": "i32", "i64": "i64"}
NAMES = {**TYPES, **WHOLE}  # in the words of Triton
PRODUCT = {"m": "in x0 y", "n": "in x1 y", "k": "in x0 x1", "g": "rest"}
CELLS = {"n": "rest", "m": "rest", "g": "rest"}
OPERANDS = {
    "a": "x0",
    "b": "x1",
    "p": "x1",
    "d": "x2",
    "t": "x2",
    "cs": "x1",
    "sn": "x2",
    "c": "y",
    "q": "x0",
    "k": "x1",
    "v": "x2",
    "o": "y",
    "e": "y1",
}
NUMBERS = {"eps": "attr eps", "by": "attr by"}  # f32, or whole numbers like the result
LETTERS = {"a": "x0", "b": "x1", "d": "x2", "c": "y", "q": "x0", "k": "x1", "v": "x2", "o": "y", "e": "y1"}  # in the names of the steps

EACH, LINE = [("n", 1024), ("m", 1), ("g", 1)], {"step x0 n": 1, "step y n": 1}  # the grid and the steps of kernels that work cell by cell


def value(arg: str, transposed: bool, table: str) -> str:
    """Where the device finds an argument, in the words of README.md."""
    if arg in OPERANDS:
        return OPERANDS[arg]
    if arg == "wrong":
        return arg
    if arg == "first":
        return f"first {table} axis"
    if arg == "count":
        return "count x0 over"
    if len(arg) == 1:
        return f"size {arg.lower()}"
    if arg in NUMBERS:
        return NUMBERS[arg]
    operand, loop = LETTERS[arg[1]], arg[2]
    if loop == "o":
        loop = "n" if transposed else "k"
    return f"step {operand} {loop}"


@dataclass
class Build:
    """The kernels of one folder.

    The device takes the first one that fits, so of several for an instruction the one for everything is the last.
    """

    folder: pathlib.Path
    arch: int
    entries: list[dict[str, Any]] = field(default_factory=list)

    def all(self) -> None:
        for t in ("bf16", "f16"):
            self.matmul(t)
            self.attention(t)
        self.matmul_f32()
        for t in TYPES:
            self.two(t)
            self.each(t)
            self.causal(t)
            self.rmsnorm_apply(t)
            self.lines(t)
        self.topk()
        for t in WHOLE:
            self.whole_cells(t)
            self.whole_lines(t)
        self.convert()
        self.whole_numbers()
        self.rows()

    def write(self) -> None:
        (self.folder / "kernels.json").write_text(json.dumps({"format": 1, "kernels": self.entries}, indent=2) + "\n")

    @staticmethod
    def args(kernel, constants: dict, but: tuple) -> tuple:
        """The arguments that are left when some are constants."""
        kernel.create_binder()
        return tuple(n for n in kernel.arg_names if n not in constants and n not in but and n not in ("num_warps", "wrong"))

    def compiled(self, kernel, dtypes: dict, constants: dict, warps: int, multiple: tuple):
        """The result of the compiler, and the names of the arguments that are left."""
        kernel.create_binder()
        types = {**{a: f"*{NAMES[t]}" for a, t in dtypes.items()}, "wrong": "*i32", **dict.fromkeys(NUMBERS, WHOLE.get(dtypes["c"], "fp32")), **dict.fromkeys(constants, "constexpr")}
        signature = {n: types.get(n, "i32") for n in kernel.arg_names}
        attrs = {(kernel.arg_names.index(n),): [["tt.divisibility", 16]] for n in multiple}
        source = kernel.ASTSource(fn=kernel, constexprs=constants, signature=signature, attrs=attrs)
        target = GPUTarget("cuda", self.arch, 32)
        options = triton.compiler.make_backend(target).parse_options({"num_warps": warps}).__dict__
        return triton.compile(source, target=target, options=options), [n for n in kernel.arg_names if n not in constants]

    def add(
        self, name, kernel, instruction, dtype, constants, warps, loops, grid, needs, aligned=False, transposed=False, over=(), own=None, **more
    ):
        """`own` are the operands whose element type is not `dtype`, and `more` are fields that few kernels have."""
        # Triton makes one access of many only if it knows that addresses, steps and sizes are multiples of 16. `M` changes no address
        multiple = aligned if isinstance(aligned, tuple) else self.args(kernel, constants, but=("M", *NUMBERS)) if aligned else ()
        dtypes = {**dict.fromkeys(OPERANDS, dtype), **(own or {})}
        c, args = self.compiled(kernel, dtypes, {**constants, "num_warps": warps}, warps, multiple)
        assert not getattr(c.metadata, "global_scratch_size", 0), f"{name} needs scratch memory"
        file = f"{name.replace(' ', '_')}.cubin"
        (self.folder / file).write_bytes(c.asm["cubin"])
        said = [
            {
                "name": a,
                "type": "ptr" if a in OPERANDS or a == "wrong" else WHOLE.get(dtypes["c"], "f32") if a in NUMBERS else "i32",
                "value": value(a, transposed, more.get("rows", {}).get("of", "y")),
            }
            for a in args
        ]
        for a in said:
            if a["name"] in multiple:
                a["multiple"] = 16
            if instruction in ("rotate_half", "turn") and a["name"] == "N" and not aligned:
                a["multiple"] = 2  # not a hint: the kernel does not know what to do with an odd one
        said += [{"name": n, "type": "ptr", "value": "null"} for n in ("global_scratch", "profile_scratch")]
        self.entries.append(
            {
                "name": name,
                "file": file,
                "entry": c.metadata.name,
                "arch": self.arch,
                "instruction": instruction,
                "types": {**more.pop("types", {}), **{OPERANDS[a]: dtypes[a] for a in args if a in OPERANDS}},
                "loops": loops,
                **({"zeros": "k"} if transposed else {}),
                "args": said,
                "needs": needs,
                "grid": [{"loop": loop, "by": by} for loop, by in grid],
                "block": [32 * warps, 1, 1],
                "warps": warps,
                "shared": c.metadata.shared,
                "over": list(over),
                **more,
            }
        )

    def matmul(self, t: str) -> None:
        """The product, where Triton may read many cells at once, and for any sizes."""
        most = ("a", "b", "K", "sag", "sam", "sbg", "sbo")
        for name, transposed, aligned in (("", False, True), (" transposed", True, True), (" any size", True, most)):
            shape = {"BM": 64, "BN": 64, "BK": 32, "BUF": 3, "W": 2, "TB": transposed}
            needs = {"step x0 k": 1, "step x1 k" if transposed else "step x1 n": 1, "step y n": 1}
            grid = [("m", 64), ("n", 64), ("g", 1)]
            self.add(f"matmul {t}{name}", products.matmul_kernel, "matmul", t, shape, 4, PRODUCT, grid, needs, aligned, transposed)

    def attention(self, t: str) -> None:
        """One kernel for scores, mask, softmax and sum."""
        # a program defines it: op causal_attention q{*, tok, d}, k{*, past, d}, v{*, past, d} → {*, tok, d} whole tok, whole past, whole d
        loops = {"m": "in x0 y", "k": "in x1 x2", "d": "attr d", "g": "rest"}
        needs = {"size d": 64, **{f"step {x} d": 1 for x in ("x0", "x1", "x2", "y")}}
        sizes, grid = {"BM": 128, "BN": 64, "D": 64, "BUF": 2}, [("m", 128), ("g", 1)]
        steps = ("q", "k", "v", "o", "sqg", "sqm", "skg", "skk", "svg", "svk", "sog", "som")
        self.add(f"causal attention {t}", products.causal_attention_kernel, "causal_attention", t, sizes, 4, loops, grid, needs, steps)

    def matmul_f32(self) -> None:
        """It has no use for the units that multiply tiles, which take only 16 bits."""
        self.add(
            "matmul f32",
            products.matmul_f32_kernel,
            "matmul",
            "f32",
            {"BM": 64, "BN": 32, "BK": 32},
            4,
            PRODUCT,
            [("m", 64), ("n", 32), ("g", 1)],
            {"step y n": 1},
        )

    def two(self, t: str) -> None:
        """Two operands, cell by cell."""
        dense = {**LINE, "step x1 n": 1}
        for op in ("add", "sub", "mul", "div", "maximum", "minimum"):
            tile, long = {"OP": op, "NAN": PropagateNan.ALL, "BM": 16, "BN": 64}, {"OP": op, "NAN": PropagateNan.ALL, "BN": 1024}
            short = self.args(cells.tile_kernel, tile, but=())  # `M` too: with fewer lines it would be slow
            self.add(f"{op} {t} tiles", cells.tile_kernel, op, t, tile, 4, CELLS, [("n", 64), ("m", 16), ("g", 1)], dense, short, over=(0, 1))
            self.add(f"{op} {t} lines", cells.cells_kernel, op, t, {**long, "san": 1, "sbn": 1}, 4, CELLS, EACH, dense, True, over=(0, 1))
            self.add(f"{op} {t}", cells.cells_kernel, op, t, long, 4, CELLS, EACH, {"step y n": 1}, over=(0, 1))

    def each(self, t: str) -> None:
        """One operand, cell by cell."""
        for op in ("silu", "exp", "log", "cos", "sin", "sqrt", "scale", "offset", "clamp_min", "clamp_max"):
            each = {"OP": op, "NAN": PropagateNan.ALL, "BN": 1024, **({"by": 0.0} if op in ("silu", "exp", "log", "cos", "sin", "sqrt") else {})}
            self.add(f"{op} {t} lines", cells.each_kernel, op, t, {**each, "san": 1}, 4, CELLS, EACH, LINE, True, over=(0,))
            self.add(f"{op} {t}", cells.each_kernel, op, t, each, 4, CELLS, EACH, {"step y n": 1}, over=(0,))

    def causal(self, t: str) -> None:
        """Cells that are not seen become -inf or 0."""
        for fill in ("inf", "zero"):
            # in a line of scores only the t differ
            row, whole = {"san": 1, "sbn": 0, "sdn": 1}, {"p": "i32", "t": "i32"}
            needs = {**LINE, "step x1 n": 0, "step x2 n": 1}
            wide = ("a", "t", "c", "N", "sag", "sam", "sdg", "sdm", "scg", "scm")
            name, how = f"causal_{fill}", {"FILL": fill, "BN": 1024}
            self.add(f"{name} {t} lines", cells.causal_kernel, name, t, {**how, **row}, 4, CELLS, EACH, needs, wide, over=(0,), own=whole)
            self.add(f"{name} {t}", cells.causal_kernel, name, t, how, 4, CELLS, EACH, {"step y n": 1}, over=(0,), own=whole)

    def rmsnorm_apply(self, t: str) -> None:
        """The second half of `rmsnorm`, which gets the sums of squares."""
        # all n of a line have the same sum of squares
        row, needs = {"BN": 1024, "san": 1, "sbn": 0}, {**LINE, "step x1 n": 0}
        wide, name, kernel = ("a", "c", "N", "sag", "sam", "scg", "scm"), "rmsnorm_apply", cells.rmsnorm_apply_kernel
        self.add(f"{name} {t} lines", kernel, name, t, row, 4, CELLS, EACH, needs, wide, over=(0,))
        self.add(f"{name} {t}", kernel, name, t, {"BN": 1024}, 4, CELLS, EACH, {"step y n": 1}, over=(0,))

    def lines(self, t: str) -> None:
        """Every start does one line."""
        total = {"step x0 n": 1, "step y n": 0}
        for op, kernel, axis, needs, over in (
            ("rmsnorm", lines.rmsnorm_kernel, "over", LINE, (0,)),
            ("softmax", lines.softmax_kernel, "over", LINE, (0,)),
            ("amax", lines.amax_kernel, "over", total, ()),
            ("sum", lines.sum_kernel, "over", total, ()),
            ("sumsq", lines.sum_kernel, "over", total, ()),
            ("rotate_half", lines.rotate_half_kernel, "axis", LINE, ()),
            ("turn", lines.turn_kernel, "axis", {**LINE, "step x1 n": 1, "step x2 n": 1}, ()),
        ):
            for name, aligned in ((" lines", True), ("", False)):
                loops, grid = {**CELLS, "n": f"attr {axis}"}, [("m", 1), ("g", 1)]
                how = {"BN": 512, **({"SQUARES": op == "sumsq"} if kernel is lines.sum_kernel else {})}
                self.add(f"{op} {t}{name}", kernel, op, t, how, 4, loops, grid, needs, aligned, over=over)

    def topk(self) -> None:
        """Two results: the largest cells and where they are."""
        loops, own = {"n": "attr over", "k": "in y y1", "m": "rest", "g": "rest"}, {"e": "i32"}
        needs = {"step x0 n": 1, "step x0 k": 0, "step y n": 0, "step y1 n": 0}
        # the bits of infinity, which whole numbers do not have
        for t, inf in (("bf16", 0x7F80), ("f16", 0x7C00), ("f32", 0x7F800000), ("i32", 0), ("i64", 0)):
            how = {"INF": inf, "LEAST": -(2 ** (63 if t == "i64" else 31)), "BN": 512}
            for name, aligned in ((" lines", ("a", "N", "sag", "sam")), ("", False)):
                self.add(f"topk {t}{name}", topk.topk_kernel, "topk", t, how, 4, loops, [("m", 1), ("g", 1)], needs, aligned, own=own)

    def whole_cells(self, t: str) -> None:
        """Whole numbers, cell by cell."""
        dense = {**LINE, "step x1 n": 1}
        for op in ("maximum", "minimum"):
            long = {"OP": op, "NAN": PropagateNan.ALL, "BN": 1024}
            self.add(f"{op} {t} lines", cells.cells_kernel, op, t, {**long, "san": 1, "sbn": 1}, 4, CELLS, EACH, dense, True, over=(0, 1))
            self.add(f"{op} {t}", cells.cells_kernel, op, t, long, 4, CELLS, EACH, {"step y n": 1}, over=(0, 1))
        for op in ("clamp_min", "clamp_max"):
            each = {"OP": op, "NAN": PropagateNan.ALL, "BN": 1024}
            self.add(f"{op} {t} lines", cells.each_kernel, op, t, {**each, "san": 1}, 4, CELLS, EACH, LINE, True, over=(0,))
            self.add(f"{op} {t}", cells.each_kernel, op, t, each, 4, CELLS, EACH, {"step y n": 1}, over=(0,))

    def whole_lines(self, t: str) -> None:
        """Whole numbers, a line at a time."""
        # the runtime holds numbers as f64, so it has only the i64 below 2^53
        loops, grid, needs = {**CELLS, "n": "attr over"}, [("m", 1), ("g", 1)], {"step x0 n": 1, "step y n": 0}
        for name, aligned in ((" lines", True), ("", False)):
            how = {"BITS": {"i32": 31, "i64": 53}[t], "BN": 512}
            self.add(f"sum {t}{name}", lines.sum_whole_kernel, "sum", t, how, 4, loops, grid, needs, aligned)
            how = {"LEAST": {"i32": -(2**31), "i64": -(2**63)}[t], "BN": 512}
            self.add(f"amax {t}{name}", lines.amax_whole_kernel, "amax", t, how, 4, loops, grid, needs, aligned)

    def convert(self) -> None:
        """The same numbers in another type."""
        each = {"OP": "convert", "NAN": PropagateNan.ALL, "BN": 1024, "by": 0.0}
        for x, y in (("i32", "f32"), ("bf16", "f32"), ("f32", "bf16"), ("f16", "f32"), ("f32", "f16")):
            name, own = f"convert {x} {y}", {"a": x}
            self.add(f"{name} lines", cells.each_kernel, "convert", y, {**each, "san": 1}, 4, CELLS, EACH, LINE, True, own=own)
            self.add(name, cells.each_kernel, "convert", y, each, 4, CELLS, EACH, {"step y n": 1}, own=own)

    def whole_numbers(self) -> None:
        """A mask of whole numbers, and positions."""
        own, how = {"p": "i32", "t": "i32"}, {"FILL": "zero", "BN": 1024}
        self.add("causal_zero i32", cells.causal_kernel, "causal_zero", "i32", how, 4, CELLS, EACH, {"step y n": 1}, over=(0,), own=own)
        self.add("position", cells.position_kernel, "position", "i32", {"BN": 1024}, 4, {"n": "attr axis"}, [("n", 1024)], {})

    def rows(self) -> None:
        """Rows that an operand names."""
        loops, grid = {"a": "attr axis", "i": "in x1 x2", "n": "rest", "g": "rest"}, [("n", 1024), ("i", 1), ("g", 1)]
        for t in (*TYPES, "i32"):
            # the result begins as x0, so the kernel does not get x0
            table = {"own": {"b": "i32"}, "types": {"x0": t}, "over": (0,), "keeps": 0, "rows": {"operand": 1, "of": "y", "axis": "axis"}}
            numbers = {"step x1 a": 0, "step x2 a": 0}  # neither has the axis
            needs = {**numbers, "step x1 n": 0, "step x2 n": 1, "step y n": 1}
            row, wide = {"ROWS": True, "BN": 1024, "sbn": 0, "sdn": 1, "scn": 1}, ("d", "c", "N", "sdg", "sdi", "scg", "sca")
            self.add(f"update {t} lines", rows.update_kernel, "update", t, row, 4, loops, grid, needs, wide, **table)
            self.add(f"update {t}", rows.update_kernel, "update", t, {"ROWS": False, "BN": 1024}, 4, loops, grid, numbers, **table)
            # the axis is only in the table
            loops_of, table = {**loops, "i": "in x1 y"}, {"own": {"b": "i32"}, "rows": {"operand": 1, "of": "x0", "axis": "axis"}}
            numbers = {"step x1 a": 0, "step y a": 0}
            needs = {**numbers, "step x0 n": 1, "step x1 n": 0, "step y n": 1}
            row, wide = {"ROWS": True, "BN": 1024, "san": 1, "sbn": 0, "scn": 1}, ("a", "c", "N", "sag", "saa", "scg", "sci")
            self.add(f"lookup {t} lines", rows.lookup_kernel, "lookup", t, row, 4, loops_of, grid, needs, wide, **table)
            self.add(f"lookup {t}", rows.lookup_kernel, "lookup", t, {"ROWS": False, "BN": 1024}, 4, loops_of, grid, numbers, **table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--arch", type=int, default=89)
    given = parser.parse_args()
    given.folder.mkdir(parents=True, exist_ok=True)
    # Triton asks its driver which GPU there is, and stops if there is none. Nothing is started here, so it only has to know the target
    driver.set_active(SimpleNamespace(get_current_target=lambda: GPUTarget("cuda", given.arch, 32)))
    build = Build(given.folder, given.arch)
    build.all()
    build.write()
    print(f"{len(build.entries)} kernels in {given.folder}")


if __name__ == "__main__":
    main()
