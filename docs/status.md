# Status and limits

Moonlet is experimental and under active development. The Python names and the format of the files can change in any release, and these things do not work yet:

| You want to | Now |
|---|---|
| train a model | not possible: there are no gradients, losses or optimizers |
| let Moonlet find the best placement | it does what your placement says, or says why it cannot. To compare two, see [Compare placements](plan/compare.md) |
| run a large model fast | `moonlet run` is for small sizes on one computer, on the CPU. A GPU has been used only in an [example](../examples/cuda/src/lib.rs) |
| divide an image or a sequence and exchange only its edges | every device gets all windows |
| compute only the chosen experts of a mixture | needs [an instruction of your own](examples/moe.md) |
| check a backward pass of a PyTorch program, or a run on several computers | has not been tried. With NCCL, runs on two GPUs of one computer have been |

All limits, with their reasons: [of a model](models/limits.md), [of plans and the compiler](status/compiler.md), and [of running, and times](status/running.md).

## The verifier

- **It checks consistency, not intent:** [what it does not find](commands/check.md#what-it-does-not-find).

## Following a PyTorch program

[`plan.follow`](pytorch.md) compares the logs of a run with a plan.

- **It does not know every operation** ([what it knows](pytorch/known.md)). If it meets another one, it tries to compute small tensors with random inputs, and says `different` or `looks equal`. It cannot compute every operation of PyTorch: with the others the answer is `unclear`, also for a right program.
- **It refuses plans** with sizes that are known only later, with several programs, or with other communication than `all_reduce`, `switch_reduce`, `all_gather`, `all_to_all` and `send`. A `send` of a part of a sum is refused too.
- **It does not understand `reduce` and `gather`** in a run, nor a `scatter` of anything but [an input](pytorch/broadcast.md), nor a `broadcast` in the place of another exchange. The answer is then mostly `unclear`, also if the numbers are right. An exchange of another kind is understood in some cases, such as a `reduce_scatter` for an `all_reduce` ([more](pytorch/other-exchanges.md#an-exchange-of-another-kind)).
- **It checks one forward call,** and not gradients or speed. It does not see everything there, such as a wrong kernel: [what no answer shows](pytorch/proof.md#what-no-answer-shows).
- **It does not know the answer for many right programs,** and calls some of them `different`. In the tests with [`inputs=`](pytorch/weights.md) it called no wrong one right: [how often, for random programs and reported bugs](benchmarks/mistakes.md). With NCCL, only two GPUs of one computer have been tried.
- **Code that a library divides** has been checked only in small tests: with `DTensor`, and [two layers of LitGPT](examples/bias-in-litgpt.md).
- **PyTorch 2.14 to 2.16 only,** because the log uses parts of PyTorch that are not public. One real model has been tried: SmolLM2-135M on three processes of a CPU.
