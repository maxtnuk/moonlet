"""Write a model as Python functions over named axes, and get a logical program.

The functions are never run. `build` reads their source and evaluates it, so functions, names and loops over layers
are still there in the text that comes out.
"""

from ._build import build
from ._check import Model
from ._problem import ModelError, Problem
from .ops import dot, put, rename, rmsnorm, rotate_half, silu, softmax, sort, take, top_k
from .weights import Params, Stack, Tensor

__all__ = [
    "Model",
    "ModelError",
    "Params",
    "Problem",
    "Stack",
    "Tensor",
    "build",
    "dot",
    "put",
    "rename",
    "rmsnorm",
    "rotate_half",
    "silu",
    "softmax",
    "sort",
    "take",
    "top_k",
]
