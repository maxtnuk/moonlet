"""What check.py says of right and wrong models: python verdicts.py <check.py> <moonlet>. The exit code is 1 if check.py says something else."""

import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))

import torch
from check import check

HEAD = "import math\nimport torch\nfrom torch import nn\n"

# what it is about, example.py, the model, the exit code, and what is said
CASES = [
    (
        "an eps that is wrong shows only in small numbers",
        "def example(): return nn.LayerNorm(64, eps=1e-6, elementwise_affine=False), torch.randn(4, 64)\nnames = {'input': 'x'}",
        "f(x : {t:4, h:64}):\n  return rmsnorm(x - sum(x, over=h) / size(h), over=h, eps=1e-5)\n",
        1,
        "Only small numbers show it",
    ),
    (
        "one huge cell is no measure for the others",
        "def f(x, m): return (x * 2).masked_fill(m.bool(), -1e9)\ndef example(): return f, (torch.randn(4, 6), torch.eye(4, 6).int())",
        "f(x : {t:4, h:6}, m : {t, h} i32):\n  on = convert(m, to=f32)\n  return x * 3 * (1 - on) - on * 1e9\n",
        1,
        "DIFFERENT",
    ),
    (
        "the same numbers twice prove nothing",
        "def f(k, v): return k.exp() * v\ndef example():\n    x = torch.randn(4, 6)\n    return f, (x, x.clone())",
        "f(k : {t:4, h:6}, v : {t, h}):\n  return exp(v) * k\n",
        0,
        "open: k and v have the same numbers",
    ),
    (
        "random numbers, though these do not matter",
        "def f(x): return x if torch.rand(()) > 2 else x * 2\ndef example(): return f, torch.randn(4, 6)",
        "f(x : {t:4, h:6}):\n  return x * 2\n",
        2,
        "the module draws random numbers",
    ),
    (
        "a rougher element type",
        "def example(): return (lambda x: x * 2), torch.randn(4, 6)",
        "f(x : {t:4, h:6}):\n  return convert(x * 2.02, to=bf16)\n",
        2,
        "cannot be compared as exactly",
    ),
    (
        "a cache that the model does not return",
        "def f(x, kc): kc[1] = x[0]; return x * 2\ndef example(): return f, (torch.randn(4, 6), torch.randn(3, 6))",
        "f(x : {t:4, h:6}):\n  return x * 2\n",
        0,
        "open: not compared: kc, which the module changes in place",
    ),
    (
        "another order of the axes",
        "def f(x, w): return x @ w\ndef example(): return f, (torch.randn(4, 6), torch.randn(6, 3))",
        "f(x : {t:4, h:6}, w : {h, o:3}):\n  return w *[h] x\n",
        0,
        "open: f has the axes in the order o, t, and the module returns t, o",
    ),
    (
        "a tensor that is read entry by entry, and a number of Python",
        "def f(x, start): return x.cumsum(1) + start\ndef example(): return f, (torch.randn(4, 4), 3)\nnames = {'x': 'x[h, t]'}\nresults = ['h, t']",
        "add(s, x):\n  return s + x, s + x\n\nf(x : {t:4, h:4}, start : {} i32):\n"
        "  s, all = repeat add over t (x[t=0] * 0 ; x)\n  return all + convert(start, to=f32)\n",
        0,
        "x[t=0] and x[t=1] exchanged: noticed",
    ),
    (
        "a weight with two axes in one dimension",
        "class Q(nn.Module):\n    def __init__(self): super().__init__(); self.q = nn.Linear(6, 8, bias=False)\n"
        "    def forward(self, x): return self.q(x).view(5, 2, 4)\n"
        "def example(): return Q(), torch.randn(5, 6)\nnames = {'q.weight': 'q[heads*hd, h]'}",
        "f(x : {t:5, h:6}, q : {heads:2, hd:4, h}):\n  return x *[h] q\n",
        0,
        "the same as the module",
    ),
    (
        "two axes in one dimension in the wrong order",
        "def f(x, q): return (x @ q.T).view(5, 2, 4)\ndef example(): return f, (torch.randn(5, 6), torch.randn(8, 6))\n"
        "names = {'q': 'q[hd·heads, h]'}",
        "f(x : {t:5, h:6}, q : {heads:2, hd:4, h}):\n  return x *[h] q\n",
        1,
        "DIFFERENT",
    ),
    (
        "two axes in one dimension that have other sizes",
        "def f(x, q): return (x @ q.T).view(5, 2, 4)\ndef example(): return f, (torch.randn(5, 6), torch.randn(8, 6))\n"
        "names = {'q': 'q[heads·hd, h]'}",
        "f(x : {t:5, h:6}, q : {heads:2, hd:3, h}):\n  return x *[h] q\n",
        2,
        "names: q has the shape [8, 6] and the axes [heads·hd, h], and q of the model is {heads:2, hd:3, h:6}",
    ),
    (
        "a tensor for each layer, and one input for all of them",
        "def f(x, a, b, c):\n    for w in (a, b, c): x = nn.functional.silu(x * w)\n    return x\n"
        "def example(): return f, (torch.randn(6), torch.randn(6), torch.randn(6), torch.randn(6))\n"
        "names = {'a': 'w@0', 'b': 'w@1', 'c': 'w@2'}",
        "one(x, w):\n  return silu(x * w)\n\nf(x : {h:6}, w : {layer:3, h}):\n  return repeat one over layer (x, w)\n",
        0,
        "w[layer=0] and w[layer=2] exchanged: noticed",
    ),
    (
        "a layer of the module that has no tensor",
        "def f(x, a, b):\n    for w in (a, b): x = nn.functional.silu(x * w)\n    return x\n"
        "def example(): return f, (torch.randn(6), torch.randn(6), torch.randn(6))\nnames = {'a': 'w@0', 'b': 'w@2'}",
        "one(x, w):\n  return silu(x * w)\n\nf(x : {h:6}, w : {layer:3, h}):\n  return repeat one over layer (x, w)\n",
        2,
        "w has 3 entries of layer, and the module has tensors for 0, 2",
    ),
    (
        "a stack of weights with two axes in one dimension",
        "def f(x, q):\n    for w in q: x = x + (x @ w.T).view(5, 2, 3).flatten(1)\n    return x\n"
        "def example(): return f, (torch.randn(5, 6), torch.randn(4, 6, 6))\nnames = {'q': 'q[layer, heads·hd, h]'}",
        "one(x, q):\n  return x + flatten(x *[h] q, heads, hd -> h)\n\n"
        "f(x : {t:5, h:6}, q : {layer:4, heads:2, hd:3, h}):\n  return repeat one over layer (x, q)\n",
        0,
        "the same as the module",
    ),
    (
        "equal cells at the edge of a topk",
        "def f(x): return x.round().topk(2, -1).indices\ndef example(): return f, torch.randn(9, 9)",
        "f(x : {t:9, h:9}):\n  v, i = topk(x, over=h, k=b:2)\n  return i\n",
        1,
        "Look at this first: a topk of the module had equal cells",
    ),
]

# A causal convolution of each channel as programs write it, and models with one thing wrong. The shapes show only some of them.
CAUSAL = (
    "def f(x, w): return nn.functional.conv1d(nn.functional.pad(x.transpose(0, 1), (2, 0)), w[:, None], groups=6).transpose(0, 1)\n"
    "def example(): return f, (torch.randn(9, 6), torch.randn(6, 3))"
)
STRIDE = (
    "def f(x, w): return nn.functional.conv1d(x[None], w, stride=2, padding=1)[0]\n"
    "def example(): return f, (torch.randn(6, 9), torch.randn(5, 6, 3))"
)
CASES += [
    (about, given, model, code, says)
    for about, given, head, formula, code, says in [
        (
            "a causal convolution",
            CAUSAL,
            "f(x : {t:9, h:6}, w : {h, k:3})",
            "sum(window(x, t -> t, k, before=2) * w, over=k)",
            0,
            "the same as",
        ),
        (
            "one that sees the next token",
            CAUSAL,
            "f(x : {t:9, h:6}, w : {h, k:3})",
            "sum(window(x, t -> t, k, before=1, after=1) * w, over=k)",
            1,
            "DIFFERENT",
        ),
        (
            "one without before",
            CAUSAL,
            "f(x : {t:9, h:6}, w : {h, k:3})",
            "sum(window(x, t -> t, k) * w, over=k)",
            2,
            "`before=` and `after=` have to be 2 together",
        ),
        (
            "a kernel that is turned round",
            CAUSAL,
            "f(x : {t:9, h:6}, w : {h, j:3})",
            "sum(window(x, t -> t, k:3, before=2) * w[j=position(k) * -1 + 2], over=k)",
            1,
            "DIFFERENT",
        ),
        (
            "a stride",
            STRIDE,
            "f(x : {h:6, t:9}, w : {o:5, h, k:3})",
            "w *[h, k] window(x, t -> s, k, stride=2, before=1, after=1)",
            0,
            "the same as",
        ),
        (
            "a stride that begins one entry later",
            STRIDE,
            "f(x : {h:6, t:9}, w : {o:5, h, k:3})",
            "w *[h, k] window(x, t -> s, k, stride=2, after=2)",
            1,
            "DIFFERENT",
        ),
        (
            "dilation for a stride",
            STRIDE,
            "f(x : {h:6, t:9}, w : {o:5, h, k:3})",
            "w *[h, k] window(x, t -> s, k, dilation=2)",
            1,
            "DIFFERENT",
        ),
        (
            "no stride",
            STRIDE,
            "f(x : {h:6, t:9}, w : {o:5, h, k:3})",
            "w *[h, k] window(x, t -> s, k, before=1, after=1)",
            2,
            "the module returns the shape [5, 5]",
        ),
    ]
    for model in [f"{head}:\n  return {formula}\n"]
]


def main():
    torch.set_num_threads(1)
    wrong = 0
    for about, example, model, code, says in CASES:
        with tempfile.TemporaryDirectory(prefix="moonlet-verdicts-") as folder:
            d = Path(folder)
            (d / "example.py").write_text(HEAD + example + "\n")
            (d / "m.logical.moonlet").write_text(model)
            (d / "work").mkdir()
            a = argparse.Namespace(example_file=str(d / "example.py"), model=str(d / "m.logical.moonlet"), function="f", example="example")
            a.seeds, a.moonlet, a.device_program = [0, 1], sys.argv[2], []
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                try:
                    got = check(a, d / "work")
                except Exception as e:  # check.py prints it and ends with 2
                    got = 2
                    print(e)
            if got != code or says not in printed.getvalue():
                wrong += 1
                print(f"---- {about}: {got}, and not {code} with {says!r}\n{printed.getvalue()}")
    print(f"{len(CASES) - wrong} of {len(CASES)} are right")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
