# Other tools

Most ideas in Moonlet are not new. [Shardy](https://github.com/openxla/shardy/blob/main/docs/sharding_representation.md#unreduced-axes) and [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md#placement-restrictions) mark partial sums too, and [PartIR](https://arxiv.org/abs/2401.11202) keeps the placement apart from the model.

| You want to | Look at |
|---|---|
| divide a program in JAX or PyTorch | [Shardy](https://github.com/openxla/shardy#status), the default in JAX, or [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md) in PyTorch |
| check PyTorch training code, with its gradients | [spmd_types](https://github.com/meta-pytorch/spmd_types) |
| verify that a divided model computes the same as the original | [TrainVerify](https://arxiv.org/abs/2506.15961), [Scalify](https://arxiv.org/abs/2509.10694) |
| have a good placement found for you | [PartIR](https://arxiv.org/abs/2401.11202), [DistIR](https://arxiv.org/abs/2111.05426) |

Moonlet compares a run of your code with a plan that you wrote down. [What it cannot do](status.md) is a page of its own.
