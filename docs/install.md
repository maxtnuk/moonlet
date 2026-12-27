# Install Moonlet

Moonlet is not on PyPI or crates.io, so it is installed from a copy of the repository. You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Rust](https://rustup.rs) 1.100 or newer; `rustup` gets the right version by itself.

```bash
git clone https://github.com/maxtnuk/moonlet && cd moonlet
uv sync
source .venv/bin/activate
```

`uv sync` gets Python 3.14 if you do not have it, compiles Moonlet, which takes a few minutes, and puts it with NumPy into the folder `.venv`. The versions are those of `uv.lock`. The last line uses this folder in this terminal; in a new one, write it again. After `git pull`, write `uv sync` again: it compiles only if something in Rust changed.

To install it into another environment, with Python 3.14 or newer, or with 3.12 [only to record PyTorch programs](pytorch/record.md#what-you-need), write `pip install ./crates/frontend/python` there.

This is all that you need for [Getting started](getting-started.md) and the pages under "Basics". To see that it works, in the same folder:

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
| [record a PyTorch program](pytorch.md) | PyTorch 2.14 to 2.16 | the package from above, with Python 3.12 or newer. `uv sync --group torch` installs both |
| [estimate times](cost.md) for other hardware | `cargo install --locked --path crates/compiler/cost` | |
| read these pages as a book, with plans that one can play | `cargo install mdbook`, then `mdbook build --open` | Python 3.14, NumPy and the Python package; it compiles `moonlet` first |

In the book, links to files outside of `docs/` go to the repository on GitHub.

Some pages look at results with Python and NumPy. [`moonlet build`](commands/build.md#what-is-in-one) makes executables with `cargo`, and needs the copy of the repository also after installing.
