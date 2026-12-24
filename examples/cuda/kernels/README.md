# Compiled kernels

`kernels.json` says how each kernel is called. The device reads it when it starts, and needs neither Python nor the CUDA toolkit. Each kernel is a `cubin` (or PTX) file next to it.

`build.py` makes both from the kernels in `ops`. It needs Triton 3.9 and a computer on which Triton finds an NVIDIA GPU, which need not be of the generation of `--arch`. The CUDA toolkit is not needed:

```sh
pip install triton==3.9.0
python build.py compiled --arch 89
```

The compiled files are not in the repository: they fit only one generation of GPUs, and nobody can read what is in them.

```json
{
  "format": 1,
  "kernels": [
    {
      "name": "matmul bf16",
      "file": "matmul_bf16.cubin",
      "entry": "matmul_kernel",
      "arch": 89,
      "instruction": "matmul",
      "types": { "x0": "bf16", "x1": "bf16", "y": "bf16" },
      "loops": { "m": "in x0 y", "n": "in x1 y", "k": "in x0 x1", "g": "rest" },
      "args": [
        { "name": "a", "type": "ptr", "value": "x0", "multiple": 16 },
        { "name": "b", "type": "ptr", "value": "x1", "multiple": 16 },
        { "name": "c", "type": "ptr", "value": "y", "multiple": 16 },
        { "name": "M", "type": "i32", "value": "size m" },
        { "name": "N", "type": "i32", "value": "size n", "multiple": 16 },
        { "name": "K", "type": "i32", "value": "size k", "multiple": 16 },
        { "name": "sag", "type": "i32", "value": "step x0 g", "multiple": 16 },
        { "name": "sam", "type": "i32", "value": "step x0 m", "multiple": 16 },
        { "name": "sbg", "type": "i32", "value": "step x1 g", "multiple": 16 },
        { "name": "sbo", "type": "i32", "value": "step x1 k", "multiple": 16 },
        { "name": "scg", "type": "i32", "value": "step y g", "multiple": 16 },
        { "name": "scm", "type": "i32", "value": "step y m", "multiple": 16 },
        { "name": "global_scratch", "type": "ptr", "value": "null" },
        { "name": "profile_scratch", "type": "ptr", "value": "null" }
      ],
      "needs": { "step x0 k": 1, "step x1 n": 1, "step y n": 1 },
      "grid": [ { "loop": "m", "by": 64 }, { "loop": "n", "by": 64 }, { "loop": "g", "by": 1 } ],
      "block": [128, 1, 1],
      "warps": 4,
      "shared": 24576,
      "over": []
    }
  ]
}
```

**`args`** are all parameters of the compiled kernel, in its order. Arguments that were constants when it was compiled are not among them, and Triton adds two pointers at the end that these kernels do not use. When a kernel is loaded, the number and the sizes of its parameters are compared with this list.

- `type` is `ptr`, `i32`, `i64` or `f32`.
- `multiple` is what the kernel relies on, first of all what the compiler was told (`tt.divisibility`): for a pointer in bytes, for a number the number itself. **A kernel gives wrong results if this is left out and does not hold**, so say it for every hint.

Say it wherever it can be true, also for the result, and put a second kernel without hints behind it in the file for everything else. When Triton compiles while a program runs, it sees the values and does this by itself; here nobody else does. Without it, cells are read and written one by one: one layer of a Llama with 512 tokens takes 0.78 ms instead of 0.53 on an RTX 4060 Ti.

**`value`** is where an argument comes from:

| Text | Value |
|---|---|
| `x0`, `x1`, `y` | the address of the first cell of an operand, or of the result. If there are more results, `y1` is the second one |
| `size m` | how many cells the loop `m` has |
| `step x0 m` | how many cells further the next one along `m` is. 0 if the operand does not have the axis |
| `attr eps` | a number of the instruction. If the argument is an `i32` or an `i64`, a number that is not whole or too large is refused before the run |
| `first y axis` | the number, in the whole value, of the first cell of the result (or of an operand: `first x0 axis`) that this device has, along the axis that the attribute `axis` names. Its loop can only be the first of the `grid` |
| `count x0 over` | how many cells the whole axis that the attribute `over` names has in an operand, on all devices and without padding |
| `wrong` | the address of an `i32` that is 0. **A kernel for whole numbers has to make it 1 if its type does not have a result: a sum that is too large, or the largest of no cells.** The device looks at it before the next value leaves it, and stops the run |
| `null` | 0 |

**`loops`** says which axes of an instruction each loop goes over. The names of loops are small letters, and mean nothing by themselves.

| Text | Axes |
|---|---|
| `attr over` | those that the instruction names in the attribute `over=` |
| `in x0 y` | those that exactly these have, and no other operand or result |
| `rest` | any of those that belong to no other loop |

An instruction can have several results. `topk` has `y` for the cells and `y1` for their numbers, and `"k": "in y y1"` is the axis that only the results have. All results need all axes of the loops with `rest`.

So `matmul` has `"m": "in x0 y"`, `"n": "in x1 y"`, `"k": "in x0 x1"` and `"g": "rest"`. The device knows no instruction by its name: one that a program defines with an `op` line, with any number of operands, needs only an entry here. Two such kernels are in `build.py`, both with three operands: `turn` turns vectors by an angle, and `causal_attention` computes scores, mask, softmax and sum at once:

```
op turn x{*, axis}, cos{*, axis}, sin{*, axis} → {*, axis} whole axis
op causal_attention q{*, tok, d}, k{*, past, d}, v{*, past, d} → {*, tok, d} whole tok, whole past, whole d
```

The `op` line says only how the axes behave. What is computed stands in the kernel, and nothing checks that the two agree: compare the result with that of separate lines, as `tests/values.rs` does.

Neighbouring axes become one loop if their steps allow it, in every operand. If there are more axes than loops, the device starts the kernel once for each index of those that are left. It does not do that for an axis that the result does not have, or one in an attribute: these must be one loop, and the device copies the operands if they are not.

**`needs`** is what the kernel takes for granted without an argument for it. A step that is neither here nor in `args` is an error. It holds for a loop with one cell in any case. The first kernel in the file whose `types`, `needs` and `multiple` fit is taken, so put the special ones first. If none fits, the device takes the one for which the fewest cells have to be copied, and copies only the operands and results that do not fit, with steps that are multiples of what the kernel says. If that is not possible either, it copies all operands. If no kernel takes the sizes, a program with that instruction is refused before it starts. `needs` can also say `"size d": 64`, for a size that was a constant.

**`zeros`** is the name of a loop behind whose cells zeros can follow without another result, as in a sum of products. The device then adds them in the copies, up to the `multiple` of the size. The cells of the loop have to be lines in all operands that have it.

**`grid`** has one entry per dimension: the size of the loop, divided by `by` and rounded up. **`block`** is the number of threads, 32 for each of the `warps`. **`shared`** is the size of the dynamic shared memory in bytes (`metadata.shared`). `arch` is the compute capability without the dot. A cubin runs only on the same major version.

**`over`** are the operands, by number, whose place the result may take: the kernel does not read a cell again after it has written it.

**`keeps`** is the operand, by number, whose cells the result has before the kernel starts, such as the table of `update`. The kernel does not get that operand, only the result. If nobody needs the operand later and `over` has it too, the result takes its place and nothing is copied. Otherwise the device copies it first.

**`rows`** says that the cells of an operand are numbers of rows of another value: `{ "operand": 1, "of": "x0", "axis": "axis" }` for `lookup E[…], ids[…] axis=…`, and with `"of": "y"` for `update`. **The kernel has to leave out a number that is no row,** because nobody looks at the numbers before it starts. The device keeps a copy of them. Before the next value leaves it, it stops the run if one is not a row, or if a row of the result is there twice.

All kernels for the same instruction need the same `keeps` and `rows`, because the device looks at them before it chooses one.
