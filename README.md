<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/logo-dark.svg">
    <img src="docs/logo/logo.svg" alt="Moonlet" width="420">
  </picture>
</h1>

<div align="center">

**Moonlet checks whether your distributed PyTorch code divides its work the way you meant, and names the line if it does not.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-6b4fa3)](LICENSE)
[![Python 3.14 or newer](https://img.shields.io/badge/python-3.14+-6b4fa3)](docs/install.md)
[![Status: early version](https://img.shields.io/badge/status-early_version-d9731a)](docs/status.md)

[Getting started](docs/getting-started.md) · [Documentation](docs/README.md) · [Check PyTorch code](docs/pytorch.md) · [Examples](docs/examples.md) · [Benchmarks](docs/benchmarks.md) · [Specification](SPEC.md)

</div>

You write down once more, in a few lines of Python, what a layer computes and how it is divided. Moonlet compares this with one call of your code, also on CPUs. A test of the numbers says that something is wrong; this also says where.

Two ranks each have half of the columns of `x` and half of the rows of `W`, so each gets a part of the product. The bias is added before the parts are added up, and so it counts twice. All shapes are right, and PyTorch gives no error:

```python
def wrong(x, W, b):
    y = x @ W + b  # layer.py:7
    dist.all_reduce(y)
    return y
```

**1. Record it.** [`record.py`](examples/pytorch-bugs/record.py) runs with `torchrun`, and a `Log` writes down one call. `function` is `wrong` here, and `mine` has the pieces of this rank:

```python
    with torch.no_grad(), Log(folder / "logs" / name, cells=True) as log:
        log.call(function, **mine)
```

**2. Say what you meant.** This is Python, with a name for each axis. `dot` is the product that sums over `h`, and `{"gpu": "h"}` divides `h` over the GPUs. `nvlink` is only a name:

```python
def layer[tok, h, c](x: {tok, h}, W: {h, c}, b: {c}) -> {tok, c}:
    return dot(x, W, over=h) + b


model = build(layer, {"tok": 5, "h": 8, "c": 3})
gpus = Topology("gpu").group("node", 2, "nvlink")
plan = compile(Placement(model, gpus, {"gpu": "h"}))
```

**3. Compare.** [`plan.py`](examples/pytorch-bugs/bias/plan.py) has these lines, and prints `plan.follow("logs/wrong", inputs="inputs")`, where `inputs` has the whole `x`, `W` and `b`. The logs are in this repository, so this needs no PyTorch:

```console
$ cp -r examples/pytorch-bugs/bias my-bias && cd my-bias
$ python plan.py logs/wrong
different
  rank 0 1, layer.py:7: add of dot.p and b, before the ranks added up their parts, so the all_reduce in layer.py:8 gets something else than in the plan
  rank 0 1, record.py:25: cell [4, 0] of layer is 2.2617, and 6.1211 in the plan, for random inputs
$ python plan.py logs/fixed
matches
```

Line 7 adds `b` to `dot.p`, a rank's part of the product. The next line is no second mistake: it shows that the result of the call in `record.py` differs. The plan adds `b` after the `all_reduce`, as `plan.show` draws it:

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bias-dark.png">
  <img src="docs/images/bias-light.png" alt="The plan in three steps: matmul, all_reduce, add. At step 2, each GPU sends its part of the sum, dot.p, and both get the whole sum, dot.">
</picture>
</p>

We wrote this example after a [report](https://github.com/pytorch/pytorch/issues/172485) of this mistake in a real library. [Three more](docs/examples.md#mistakes-that-people-reported): a missing sum ([a picture of one](docs/pytorch.md#what-happens)), a sum over the wrong ranks, and pieces in the wrong order.

These four do the work. The first three are also for a [new model that you write and divide yourself](docs/getting-started.md), without PyTorch:

| | |
|---|---|
| **`compile`** | makes one plan for all devices, with the communication that it needs |
| **`plan.show`** | draws what each device does and sends |
| **`plan.start`** | runs the plan on this computer, one process for each device |
| **`plan.follow`** | says whether your PyTorch program does the same, and which line does not |

## Limits

- **One forward call:** no gradients, no speed, and not whether a kernel computes the right numbers.
- **`gloo` and NCCL,** the latter on two GPUs of one computer. Several computers have not been tried.
- **Not every operation** is [known](docs/pytorch/known.md). If your code uses another one, Moonlet computes both sides for a few small random inputs, which is no proof if they agree, or says `unclear`.
- **It looks for no better way to divide a model.** [Other tools](docs/other-tools.md) do.

This is an early version, and the Python names and the files may change: [status and limits](docs/status.md).

## Install

You need Python 3.14 or newer and [Rust](https://rustup.rs) 1.100 or newer. Python 3.12 is enough to [record your code](docs/pytorch/record.md#what-you-need), with PyTorch 2.14 to 2.16. In a copy of this repository:

```bash
pip install numpy ./crates/frontend/python
```

## The name

A moonlet is a tiny moon; many of them, among countless other pieces, make up Saturn's rings.

## Licence

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright The Moonlet Authors.
