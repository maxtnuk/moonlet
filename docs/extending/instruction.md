# Add an instruction

> **Provisional:** the line that defines an instruction [may change or go away](../../SPEC-PROVISIONAL.md#3-instructions-that-a-file-defines).

`sort` puts the cells along an axis in order, the smallest first: `[2, 9, 5]` → `[2, 5, 9]`. It is not a standard instruction. To add one that every device computes alone, you write a definition of one line and a function in Rust. The example is the crate [`sort-top-k`](../../examples/sort-top-k). The tools need no change: they know an instruction only by its definition.

**1. Write the definition into the file.** `whole over` says that the sorted axis must be in one piece; all others, `*`, can be split. Here `hidden` is split, so an `all_gather` comes first ([`sort-split-hidden.system.moonlet`](../../examples/sort-top-k/systems/sort-split-hidden.system.moonlet)):

```
op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:5, hidden:8/chip} f64
  nvswitch:ag1: all_gather x group=chip axis=hidden order=[0 1 2 3] → x.g : {tok:5, hidden:8} f64 ^  after(chip:ld1)
  chip:s1: sort x.g[tok, hidden] over=hidden → y : {tok:5, hidden:8} f64 ^  after(nvswitch:ag1)
  return y
```

<!-- run: moonlet show examples/sort-top-k/systems/sort-split-hidden.system.moonlet --html sorted.html 2>&1 | diff - <(printf '%s\n' 'sorted.html: open it in a browser') -->

<!-- page: sorted.html at step 2 -->

- **step 1**: `nvswitch:ag1` gives every chip the whole axis.
- **step 2**: `chip:s1` sorts, on all four chips the same. The page knows `sort` only by its definition.

`moonlet check` can already check the file: a split axis that must be whole is an error. An instruction can also have numbers, `n=number` for whole ones and `eps=decimal` for others: `clip x{*} low=decimal high=decimal → {*}`. A result can say its [element type](../../SPEC.md#37-element-types), `less a{*}, b{*} → {*} i32`; otherwise it has that of the operands.

**2. Write the computation** and add it to a backend by its name ([`src/lib.rs`](../../examples/sort-top-k/src/lib.rs), [`src/main.rs`](../../examples/sort-top-k/src/main.rs)):

```rust
pub const SORT: &str = "sort x{*, over} → {*, over} whole over";

/// The CPU backend, with `sort` and `top_k` added.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_fn(def(SORT), |c, x| c.fill_padding(vec![sort(&*c.read(0, x)?, over(c.op)?)])).expect("a new name");
    …
    all
}
```

```rust
fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&sort_top_k::backend())
}
```

`c.read(0, x)` gives the cells of the first operand that the line reads, and `c.fill_padding` writes the 0 of the padded cells. `def` and `over` are short functions of the example. For a program that builds, copy the folder [`examples/sort-top-k`](../../examples/sort-top-k), and change the paths in its [`Cargo.toml`](../../examples/sort-top-k/Cargo.toml).

**3. Test the definition.** `moonlet_runtime::check_rules` splits every axis of small random inputs, computes the pieces alone, and compares with the undivided result. It pads axes too: padded cells of a result must be 0, which `fill_padding` does. A `sort` that claims `keep over` is found this way ([`tests/values.rs`](../../examples/sort-top-k/tests/values.rs)). No other tool can notice a wrong definition.

**4. Run it:**

```console
$ moonlet split examples/sort-top-k/systems/sort-split-hidden.system.moonlet -o sort-parts
sort-parts: devices.txt p0.prog system.moonlet
$ cargo build -q --manifest-path examples/sort-top-k/Cargo.toml --target-dir sort-target
$ moonlet run sort-parts --inputs examples/sort-top-k/inputs --results sort-out --device-program chip=sort-target/debug/sort-top-k
4 devices, one process each: 1708632 1708634 1708636 1708638
y : {tok:5, hidden:8} f64 ^ → sort-out/y.npy
```

<!-- run:
python3 -c "
import numpy as np
x, y = np.load('examples/sort-top-k/inputs/x.npy'), np.load('sort-out/y.npy')
print((y == np.sort(x)).all())" | diff - <(echo True)
-->

`y.npy` has what `np.sort` makes of `x.npy`.

A backend that does not have an instruction refuses the program before the run, with a list of what is missing.

- **Executables.** `moonlet build` has only the standard instructions. A program of your own can add functions that write source for others, with `moonlet_codegen::Emitters` and `Sources::with`, as the example does.
- **Rules that cannot be written** in an `op` line, for instructions like `lookup` or `pad`, are Rust functions: `OpDef::with_code` and `moonlet::ops::register`. Then every program that reads the file must register them, and the `moonlet` command cannot read it.
- **For the tools.** `OpDef::with` can say more: that no number is rounded, as in `sort` (`exact`), so that `moonlet same` allows no more than it needs to, whose cells the result has (`cells_of`), and which operand is read only in part (`picked_from`), so that `moonlet-cost` does not count all of it.

A [model](../models/own-operations.md) can have the same line, and then call `sort(x, over=…)`. `moonlet compile` places it by its definition and writes the line into the plan ([`strongest.logical.moonlet`](../../examples/sort-top-k/models/strongest.logical.moonlet)). In Python, [the head of a function](../models/own-operations.md) says the same: `@op(whole="over")` above `def sort[*rest, over](x: {*rest, over}) -> {*rest, over}: ...`.
