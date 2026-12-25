"""Write down what a PyTorch program does, one log for each rank, for `Plan.follow` to compare with a plan.

    from moonlet.torch import Log

    with Log("logs") as log:
        log.input("x", x)                       # x of the plan
        log.input("w", w, start=[2 * rank, 0])  # this piece begins at this cell of the whole w
        y = x @ w
        dist.all_reduce(y)
        log.result(y)

A module says the same by itself: its weights and buffers have names, `forward` has names for its arguments, and what it returns is the
result. A function does this with `log.call`. `names` is for those that the plan calls something else:

    with Log("logs", model, names={"layers.{layer}.mlp.up_proj.weight": "layers_mlp_up"}):
        y = model(x)

    with Log("logs") as log:
        y = log.call(f, x, w)

Then `plan.follow("logs")` says whether every rank did what the plan says. In the same program, all ranks close their logs first:

    dist.barrier()
    if rank == 0:
        print(plan.follow(log, inputs=weights))

The cells of inputs and weights are not written, only names, shapes, element types and which tensor is which. Numbers in the program are:
the 0.5 of `x * 0.5` and of `torch.tensor(0.5)`, and also a number that the program reads from a tensor, with `item()` or in
`torch.tensor([t])`. `Log("logs", cells=True)` also writes the inputs as NumPy files, and `plan.follow("logs", inputs=…)` compares
them with the whole inputs. A line is written at once, so a rank that hangs has a log too.

What is not seen: other threads, what a compiled function does inside, and other libraries that write to the memory of a tensor. After
`numpy()` nothing is assumed about its cells any more, but only if that was called on it while the log was open.

This module needs PyTorch, which the rest of the package does not. A log has one line for each thing that happens:

    aten::mm(self=%0, mat2=%1) -> %2:float32[6,8]&2 @ train.py:12
    begin 0 c10d::allreduce_(tensors=[%2], …) group 0 [0,1] reduce sum @ train.py:13
    began 0 -> …
    waited 0

After the reduction, ` strides %2=[6,1]` says where the cells of `%2` are, if it is not contiguous.

`%2` is a tensor, with its element type, shape and memory where these are new; `!%2` is written to.
"""

# first, because it says what is wrong if PyTorch is not there, or is one that this does not work with
from ._version import _check_version as _check_version
from .log import Log

__all__ = ["Log"]
