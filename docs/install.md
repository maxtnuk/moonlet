# Install Moonlet

Moonlet is not on PyPI or crates.io, so it is installed from a copy of the repository. You need Python 3.14 or newer, or 3.12 [only for logs of PyTorch programs](pytorch/record.md#what-you-need), and [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself.

In the folder of the repository:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install numpy ./crates/frontend/python
```

The first line makes a folder for the packages of Python, and uses it in this terminal. Without it, many systems refuse the second one with `externally-managed-environment`. In a new terminal, write `source .venv/bin/activate` again. The second line compiles Moonlet, which takes a few minutes.

This is all that you need for [Getting started](getting-started.md) and the pages under "Basics". Their commands start in the folder of the repository too, where the examples are:

```console
$ python crates/frontend/python/examples/one_chip.py
True
```

`True` says that a small model gave the same on two devices as on one.

## The command `moonlet`

Some pages under "Advanced" and "Files and extensions", and those under "Commands", also use a command. It is not in the Python package, nor in a [wheel](../CONTRIBUTING.md#build-wheels-of-the-python-package) of it, so it is installed with `cargo`:

```bash
cargo install --locked --path crates/tools   # puts moonlet on your PATH
moonlet --help                               # lists its commands
```

Without installing, write `cargo run -q --bin moonlet --` in place of `moonlet`.

## What else there is

| You want to | Install | It also needs |
|---|---|---|
| [record a PyTorch program](pytorch.md) | PyTorch 2.14 to 2.16 | the package from above, with Python 3.12 or newer |
| [estimate times](cost.md) for other hardware | `cargo install --locked --path crates/compiler/cost` | |
| read these pages as a book, with plans that one can play | `cargo install mdbook`, then `mdbook build --open` | Python 3.14, NumPy and the Python package; it compiles `moonlet` first |

In the book, links to files outside of `docs/`, such as the specification, lead nowhere; on GitHub they work.

Some pages look at results with Python and NumPy. [`moonlet build`](commands/build.md#what-is-in-one) makes executables with `cargo`, and needs the copy of the repository also after installing.
