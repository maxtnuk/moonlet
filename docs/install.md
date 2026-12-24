# Install Moonlet

Moonlet is not on crates.io, so it is installed from a copy of the repository. You need [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself.

```bash
cargo install --locked --path crates/tools   # puts moonlet on your PATH
moonlet --help                               # lists its commands
```

Without installing, write `cargo run -q --bin moonlet --` in place of `moonlet`.

The commands on these pages start in the folder of the repository, where the examples are:

```console
$ moonlet check examples/matmul-2-chips.system.moonlet | head -1
examples/matmul-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
```

## What else there is

| You want to | Install | It also needs |
|---|---|---|
| write a model in Python, or [record a PyTorch program](pytorch.md) | `pip install ./crates/frontend/python` | Python 3.14 or newer; PyTorch 2.14 to 2.16 only to record |
| [estimate times](cost.md) for other hardware | `cargo install --locked --path crates/compiler/cost` | |
| read these pages as a book, with plans that one can play | `cargo install mdbook`, then `mdbook build --open` | Python 3.14, NumPy and the Python package; it compiles `moonlet` first |

In the book, links to files outside of `docs/`, such as the specification, lead nowhere; on GitHub they work.

Some pages look at results with Python and NumPy. [`moonlet build`](running/executables.md) makes executables with `cargo`, and needs the copy of the repository also after installing.
