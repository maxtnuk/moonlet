"""Records two layers of LitGPT as its `tensor_parallel` divides them, and each once more without the mistakes. The weights are small and random:

    git clone https://github.com/Lightning-AI/litgpt
    git -C litgpt checkout 5eb8e7c8be7a6c9421f6443c6a2494253ccca26d
    torchrun --nproc-per-node 2 record.py litgpt
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from moonlet.torch import Recorder

here, source = Path(__file__).parent, Path(sys.argv[1]).resolve() / "litgpt"
# tp.py imports what loads and prints a real model. No layer needs it, so that only PyTorch has to be installed
for name, folder in {"litgpt": source, "litgpt.generate": source / "generate"}.items():
    sys.modules[name] = ModuleType(name)
    sys.modules[name].__path__ = [str(folder)]
unused = "lightning lightning.fabric lightning.fabric.plugins lightning.fabric.utilities litgpt.generate.base litgpt.constants litgpt.prompts litgpt.tokenizer litgpt.utils litgpt.scripts litgpt.scripts.convert_hf_checkpoint"
sys.modules |= {name: MagicMock() for name in unused.split()}
torch_gelu = F.gelu


def gelu(x, approximate="none"):
    return torch_gelu(x, approximate=approximate)


F.gelu = gelu  # `ops=` takes a function that is written in Python

from litgpt.generate.tp import tensor_parallel
from litgpt.model import GPT


def small(name, **sizes):
    torch.manual_seed(1)
    model = GPT.from_name(name, n_layer=1, n_embd=6, n_head=2, intermediate_size=12, block_size=5, padded_vocab_size=10, **sizes).eval()
    for weight in model.parameters():
        weight.data.normal_(0, 0.3)
    return model


def bias_after_the_sum(mlp):
    bias, mlp.proj.bias = mlp.proj.bias, None
    mlp.register_forward_hook(lambda module, inputs, y: y + bias)  # after the all_reduce, which is a hook too


def by_rank(qkv, ranks):
    """Puts the rows in an order in which one cut gives each rank its part of q, of k and of v."""
    parts = [part.chunk(ranks) for part in qkv.weight.data.chunk(3)]
    qkv.weight.data = torch.cat([part[rank] for rank in range(ranks) for part in parts])


def three(qkv):
    """The parts of the joined weight, as tensors that can have a name."""
    q, k, v = (part.clone() for part in qkv.weight.detach().chunk(3))
    return {"q": q, "k": k, "v": v}


def save(folder, whole):
    if dist.get_rank() == 0:
        folder.mkdir(parents=True, exist_ok=True)
        for name, tensor in whole.items():
            np.save(folder / f"{name}.npy", tensor.detach().numpy())


def name_inputs(rec, mine, axes, divided):
    rank, ranks = dist.get_rank(), dist.get_world_size()
    for name, tensor in mine.items():
        cut = [axis in divided for axis in axes[name].split(",")]
        start = [rank * n if c else 0 for n, c in zip(tensor.shape, cut)]
        rec.input(name, tensor, axes=axes[name].split(","), start=start, whole=[ranks * n if c else n for n, c in zip(tensor.shape, cut)])


def record_mlp(folder, fixed):
    model = small("pythia-14m")
    mlp, x = model.transformer.h[0].mlp, torch.randn(1, 5, 6)
    axes = {"x": "b,tok,hidden", "up": "ffn,hidden", "up_bias": "ffn", "down": "hidden,ffn", "down_bias": "hidden"}
    weights = lambda: {"x": x, "up": mlp.fc.weight, "up_bias": mlp.fc.bias, "down": mlp.proj.weight, "down_bias": mlp.proj.bias}
    save(here / "inputs", weights())
    tensor_parallel(fabric, model)
    mine = weights()
    if fixed:
        bias_after_the_sum(mlp)
    with torch.no_grad(), Recorder(folder, cells=True, ops={"act": gelu}) as rec:
        name_inputs(rec, mine, axes, {"ffn"})
        rec.result(mlp(x))


def record_gemma(folder, fixed):
    model = small("Gemma-7b", head_size=4)
    block, ids = model.transformer.h[0], torch.randint(0, 10, (1, 5), dtype=torch.int32)
    qkv, width = block.attn.qkv, model.config.n_embd
    axes = {"ids": "b,tok", "embed": "vocab,hidden", "cos": "tok,hd", "sin": "tok,hd", "norm1": "hidden", "q": "head·hd,hidden", "k": "head·hd,hidden", "v": "head·hd,hidden", "out": "hidden,head·hd", "norm2": "hidden", "gate": "ffn,hidden", "up": "ffn,hidden", "down": "hidden,ffn", "norm3": "hidden", "unembed": "vocab,hidden"}

    def weights():
        return {"ids": ids, "embed": model.transformer.wte.weight, "cos": model.cos, "sin": model.sin, "norm1": block.norm_1.weight, **three(qkv), "out": block.attn.proj.weight, "norm2": block.norm_2.weight, "gate": block.mlp.fc_1.weight, "up": block.mlp.fc_2.weight, "down": block.mlp.proj.weight, "norm3": model.transformer.ln_f.weight, "unembed": model.lm_head.weight}

    heads = {"q": (2, 4, 6), "k": (2, 4, 6), "v": (2, 4, 6), "out": (6, 2, 4)}
    save(here / "gemma/inputs", {name: tensor.reshape(heads.get(name, tensor.shape)) for name, tensor in weights().items()})
    if fixed:
        by_rank(qkv, dist.get_world_size())
    tensor_parallel(fabric, model)
    if fixed:
        model.config.n_embd = width
    mine = weights()
    with torch.no_grad(), Recorder(folder, cells=True, ops={"act": gelu}) as rec:
        name_inputs(rec, mine, axes, {"head·hd", "ffn"})
        # the same numbers again, because the recording has to say that the weight is q, k and v joined
        del qkv.weight
        qkv.weight = torch.cat([mine["q"], mine["k"], mine["v"]])
        rec.result(model(ids))


dist.init_process_group("gloo")
fabric = SimpleNamespace(world_size=dist.get_world_size(), global_rank=dist.get_rank())
for name, fixed in {"wrong": False, "fixed": True}.items():
    record_mlp(here / "run" / name, fixed)
    record_gemma(here / "gemma/run" / name, fixed)
dist.destroy_process_group()
