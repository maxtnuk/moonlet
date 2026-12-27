# Limits

What Moonlet cannot do so far. Look for what you want to do:

| You want to | Now | More |
|---|---|---|
| train a model | not possible: there are no gradients, losses or optimizers | [model](limits/model.md) |
| let Moonlet find the best placement | it does what your placement says, or says why it cannot. You can [compare two](plan/compare.md) | [compiler](limits/compiler.md) |
| run a large model fast | `moonlet run` is for small sizes on one computer, on the CPU | [running](limits/running.md) |
| run a plan on a GPU | only with an [example](../examples/cuda/src/lib.rs) | [running](limits/running.md#a-gpu) |
| trust an estimated time | it leaves out some of what makes devices wait | [running](limits/running.md#times) |
| divide an image or a sequence and exchange only its edges | every device gets all windows | [model](limits/model.md) |
| compute only the chosen experts of a mixture | needs [an instruction of your own](examples/moe.md) | |
| leave a size open | not for every axis, and not in every command | [model](limits/model.md#a-size-that-is-left-open) |
| check a backward pass of a PyTorch program, or a run on several computers | has not been tried | [PyTorch](limits/pytorch.md) |
| get an answer for every PyTorch program | right ones can be `unclear`, and some are called `different` | [PyTorch](limits/pytorch.md) |
| draw a long run, or its times with NCCL | at most 25000 lines, and no times | [pages](limits/page.md) |

What can change in the next release, and what Moonlet has been tried with, is under [Status](status.md).
