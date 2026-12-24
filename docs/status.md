# Status and limits

This is an early version. The format of the files may change in any release, and these things do not work yet:

| You want to | Now |
|---|---|
| train a model | not possible: there are no gradients, losses or optimizers |
| let Moonlet find the best placement | it does what your placement says, or says why it cannot. To compare two, see [Compare what two placements send](placements/compare.md) |
| run a large model fast | `moonlet run` is for small sizes on one computer, on the CPU. A GPU has been used only in an [example](../examples/cuda/src/lib.rs) |
| divide an image or a sequence and exchange only its edges | every device gets all windows |
| compute only the chosen experts of a mixture | needs [an instruction of your own](examples/moe.md) |
| check a backward pass of a PyTorch program, or a run with NCCL | has not been tried |

All limits, with their reasons: [models and plans](status/format.md), [the compiler](status/compiler.md), [running, and times](status/running.md).

## The verifier

- **It checks consistency, not intent.** It does not notice `mul` where `add` was meant, because the types are the same ([SPEC 4](../SPEC.md#4-what-can-be-judged-and-by-what)). [`moonlet same`](comparing/model.md) can, if there is a model, or if there is a right version to compare with and the backend can run both.

## Following a PyTorch program

[`moonlet follow`](pytorch.md) compares the logs of a run with a plan.

- **It does not know every operation** ([what it knows](pytorch/known.md)). If it meets another one, it tries to compute small tensors with random inputs, and says `different` or `looks equal`. It cannot compute every operation of PyTorch: with the others the answer is `unclear`, also for a right program.
- **It refuses plans** with sizes that are known only later, with several programs, or with other communication than `all_reduce`, `switch_reduce`, `all_gather` and `send` of whole values.
- **It does not understand `reduce` and `gather`** in a run, nor a `scatter` of anything but [an input](pytorch/broadcast.md), nor a `broadcast` in the place of another exchange. The answer is then mostly `unclear`, also if the numbers are right. An exchange of another kind is understood in some cases, such as a `reduce_scatter` for an `all_reduce` ([more](pytorch/exchanges.md#an-exchange-of-another-kind)).
- **It sees no wrong kernel,** because the log does not have the values that were computed.
- **PyTorch 2.14 to 2.16 only,** because the log uses parts of PyTorch that are not public. Backward passes and NCCL have not been tried. One real model has: SmolLM2-135M on three processes of a CPU.
