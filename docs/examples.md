# All examples

Each page of the first table is one small task: the code, what it prints, what its parts mean, and a picture of what the devices do. You need not run anything to follow it. The files are in the repository, and the last line of a page, *Try it*, has the command for its file. It starts in the folder of the repository, after [installing](install.md).

| Task | Page |
|---|---|
| write a model, divide it over two chips and run it | [Getting started](getting-started.md) |
| divide attention over two chips | [Attention, divided by heads](examples/attention.md) |
| keep a cache on the chips | [A cache of keys and values](examples/cache.md) |
| divide a convolution | [A convolution](examples/convolution.md) |
| compute only the experts that a token needs | [A mixture of experts](examples/moe.md) |
| see that one placement sends almost three times as much as another | [Linear attention](examples/linear-attention.md) |
| divide 5 tokens over 2 chips | [Divide a size that does not come out even](placements/uneven.md) |
| divide a model over chips, nodes and racks | [Eight chips on three levels](examples/levels.md) |
| put one half of the layers on each of two nodes | [Put layers on different nodes](placements/pipeline.md) |
| write a PyTorch module as a model, and prove it | [A PyTorch module](examples/pytorch-module.md) |
| find a sum that a PyTorch program forgot | [A missing all_reduce](examples/missing-all-reduce.md) |

Larger ones are in the folder [`examples`](../examples), with a README each, or as a crate of its own that [adds something to Moonlet](extending.md).

## Mistakes that people reported

Small PyTorch programs, written after public reports. Each page has the wrong program, what `plan.follow` says about it, and the right one.

| What went wrong | Page |
|---|---|
| a number is added on every rank, before the sum | [A bias that is added twice](examples/bias-twice.md) |
| a sum is missing, and each rank takes the mean of its own piece | [A mean without the other ranks](examples/mean-of-a-piece.md) |
| a sum goes over the wrong ranks | [A sum over the wrong group](examples/wrong-group.md) |
| pieces are sent with their axes in one order and read in another | [Pieces in another order](examples/pieces-in-another-order.md) |

One page has runs of a library itself, with small random weights: [A bias added twice in LitGPT](examples/bias-in-litgpt.md).
