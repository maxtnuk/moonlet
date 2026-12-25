# Status and limits

This is an early version. The format of the files may change in any release, and these things do not work yet:

| You want to | Now |
|---|---|
| train a model | not possible: there are no gradients, losses or optimizers |
| let Moonlet find the best placement | it does what your placement says, or says why it cannot. To compare two, see [Compare placements](plan/compare.md) |
| run a large model fast | `moonlet run` is for small sizes on one computer, on the CPU. A GPU has been used only in an [example](../examples/cuda/src/lib.rs) |
| divide an image or a sequence and exchange only its edges | every device gets all windows |
| compute only the chosen experts of a mixture | needs [an instruction of your own](examples/moe.md) |
| check a backward pass of a PyTorch program, or a run on several computers | has not been tried. With NCCL, runs on two GPUs of one computer have been |

All limits, with their reasons: [models and plans](status/format.md), [the compiler](status/compiler.md), [running, and times](status/running.md).

## The verifier

- **It checks consistency, not intent:** [what it does not find](commands/check.md#what-it-does-not-find).

## Following a PyTorch program

[`plan.follow`](pytorch.md) compares the logs of a run with a plan.

- **It does not know every operation** ([what it knows](pytorch/known.md)). If it meets another one, it tries to compute small tensors with random inputs, and says `different` or `looks equal`. It cannot compute every operation of PyTorch: with the others the answer is `unclear`, also for a right program.
- **It refuses plans** with sizes that are known only later, with several programs, or with other communication than `all_reduce`, `switch_reduce`, `all_gather` and `send` of whole values.
- **It does not understand `reduce` and `gather`** in a run, nor a `scatter` of anything but [an input](pytorch/broadcast.md), nor a `broadcast` in the place of another exchange. The answer is then mostly `unclear`, also if the numbers are right. An exchange of another kind is understood in some cases, such as a `reduce_scatter` for an `all_reduce` ([more](pytorch/exchanges.md#an-exchange-of-another-kind)).
- **It does not see everything,** such as a wrong kernel: [what the check does not see](pytorch/ci.md#what-the-check-does-not-see).
- **With NCCL it has been tried on one computer with two GPUs,** and not yet on several computers. 30,000 random programs of small layers ran there, right ones and ones with a mistake. With `--inputs`, none of the 16,050 with wrong numbers was `matches` or `looks equal`. Of the 13,683 with the right numbers, 9,270 were `matches` and 4,061 `unclear`, mostly because they send in another way than the plan, or compute in 16 bits. The 214 that were `different` read a result before they waited for it. These are the numbers after mistakes of Moonlet were fixed that the same programs had shown: before, 711 more right ones were `different`.
- **Without `--inputs` it cannot see wrong cells** in an input that says the right place: 1,075 of those programs had that, and were not found.
- **PyTorch 2.14 to 2.16 only,** because the log uses parts of PyTorch that are not public. One real model has been tried: SmolLM2-135M on three processes of a CPU.
