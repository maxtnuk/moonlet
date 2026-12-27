# moonlet follow: compare a PyTorch run with a plan

`moonlet follow` says whether a run in PyTorch did what a plan says. Here the plan is one that [`moonlet compile`](compile.md) made from `examples/llama-mlp`:

<!-- run: moonlet compile examples/llama-mlp --topo two-chips --place two-chips -o plan.system.moonlet 2>&1 | diff - <(echo 'examples/llama-mlp: model mlp, topology two-chips, placement two-chips') -->
```console
$ moonlet follow plan.system.moonlet examples/llama-mlp/run/right --inputs examples/llama-mlp/inputs
matches
```

If the run does something else, the answer names the rank and the line of its source: [an example](../pytorch.md).

In Python, this is [`plan.follow`](../pytorch/answers.md).

It reads all files in the folder that end in `.rec`, one from each rank of one run. Rank k is device k of the plan.

## Options

```console
$ moonlet follow --help
moonlet follow: whether a run in PyTorch did what a plan says

usage:
  moonlet follow <plan> <recording> [--inputs <folder>]

  --inputs <folder>  the whole inputs, as .npy files: also compares the cells

The answer is matches, different, looks equal or unclear, and which rank does something else at which line of its source.
A recording is a folder that moonlet.torch.Recorder of the Python package writes. The exit code is 0 only for matches without a condition, which needs --inputs.
```

## More

| You want to | Read |
|---|---|
| check your own program | [Check a PyTorch layer, step by step](../pytorch.md) |
| know what an answer means | [Read the answer of a comparison](../pytorch/answers.md) |
| see whether an operation is known | [PyTorch operations that are known](../pytorch/known.md) |
| compare the pieces of the weights, with `--inputs` | [Check the pieces of the weights](../pytorch/weights.md) |
| know in which order messages and collectives may be | [Exchanges and their order](../pytorch/exchanges.md) |
| say which tensor is which input | [Name the inputs and weights](../pytorch/names.md) |
| read a recording | [Format of a recording](../pytorch/recording.md) |
