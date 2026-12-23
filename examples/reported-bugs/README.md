# Mistakes that people reported

Each folder has a mistake from a public issue or pull request as a small system file, `wrong`, and the same computation without it, `right`. They show what Moonlet finds and what it does not.

| Folder | Report | What went wrong | Found by |
|---|---|---|---|
| `scalar-added-too-often` | [pytorch#172485](https://github.com/pytorch/pytorch/issues/172485) | A number is added to every summand of a sum over devices, so it counts once for each device | `check` |
| `token-from-a-piece` | [DeepSpeed#9158](https://github.com/deepspeedai/DeepSpeed/issues/9158) | Each device picks a token from its own piece of the vocabulary | `check` |
| `mean-of-means` | [torchtitan#2206](https://github.com/pytorch/torchtitan/pull/2206) | Each device divides by its own number of tokens, before the sum | `check` |
| [`nvfp4/systems`](../nvfp4/systems) | [vllm#66211](https://github.com/vllm-project/vllm/issues/66211) | Cells that share a scale are divided between two devices | the verifier with `nvfp4`, in the tests of that example |
| `pieces-in-another-layout` | [torchtitan#6258](https://github.com/pytorch/torchtitan/issues/6258) | Pieces are sent with their axes in one order and joined in another | only `compare` |
| `gathers-without-order` | [Megatron-LM#1810](https://github.com/NVIDIA/Megatron-LM/issues/1810) | Two collectives can start in another order on each device, and then wait for each other | neither |

**Written by hand.** Somebody who knew the mistake wrote these files. They are neither code of those projects nor made from it, so they do not show that Moonlet would have found the mistake there. They show whether it is noticed in a program that is written as a system file.

The right files have no violations:

```console
$ moonlet check examples/reported-bugs/*/right.system.moonlet | grep violations,
examples/reported-bugs/gathers-without-order/right.system.moonlet: 5 instructions, 0 violations, 0 notes
examples/reported-bugs/mean-of-means/right.system.moonlet: 7 instructions, 0 violations, 0 notes
examples/reported-bugs/pieces-in-another-layout/right.system.moonlet: 6 instructions, 0 violations, 0 notes
examples/reported-bugs/scalar-added-too-often/right.system.moonlet: 6 instructions, 0 violations, 0 notes
examples/reported-bugs/token-from-a-piece/right.system.moonlet: 5 instructions, 0 violations, 1 notes
```

In three of the wrong ones, `check` names the line:

```console
$ moonlet check examples/reported-bugs/{scalar-added-too-often,token-from-a-piece,mean-of-means}/wrong.system.moonlet | grep -E 'violations,|  violation '
examples/reported-bugs/scalar-added-too-often/wrong.system.moonlet: 6 instructions, 1 violations, 0 notes
  violation O3   chip:a1 (line 10): a partial sum must be reduced before it is read: {tok:4, c:3} f64 +chip, {c:3} f64
examples/reported-bugs/token-from-a-piece/wrong.system.moonlet: 4 instructions, 1 violations, 1 notes
  violation OP1  chip:t1 (line 11): top_k: axis vocab must exist and be neither split nor padded: {tok:4, vocab:6/chip} f64
examples/reported-bugs/mean-of-means/wrong.system.moonlet: 6 instructions, 3 violations, 0 notes
  violation O3   chip:d1 (line 12): sum.p is a partial sum and must be reduced before it is read: {} f64 +chip
  violation O3   chip:d1 (line 12): n.p is a partial sum and must be reduced before it is read: {} f64 +chip
  violation OP2  chip:d1 (line 12): div: the output must be {} f64, found {} f64 +chip
```

## What only the values show

A device sends its piece as `[f, two]`, and the receiver reads the same memory as `[two, f]`. The sizes match, so all types are right:

```console
$ cd examples/reported-bugs/pieces-in-another-layout
$ moonlet check wrong.system.moonlet | grep -E 'violations,|  violation '
wrong.system.moonlet: 8 instructions, 0 violations, 0 notes
$ moonlet compare right.system.moonlet wrong.system.moonlet --random 1 | sed '$d'
seed 1: different
  largest difference 1.488102545208319 at y[tok 1, f 1, two 1]: reference 0.0779108415470886, changed -1.4101917036612304; allowed 1.4101917036612303e-10
first value of the same name that differs: w.5, made by chip:u2 in the reference and chip:u2 in the changed file
  largest difference 1.4987807804450466 at w.5[f 1, two 1, d 2]; allowed 9.420055071735924e-11
  compared by name: 4 values besides the result; the same name is taken to mean the same value
$ cd ../../..
```

## What neither finds

`ag2` does not wait for `ag1` in the wrong file. That is no violation, and the values are the same:

```console
$ cd examples/reported-bugs/gathers-without-order
$ diff right.system.moonlet wrong.system.moonlet
9c9
<   nvswitch:ag2: all_gather b group=chip axis=tok order=[0 1] → b.g : {tok:4, d:3} f64 ^  after(chip:ld2, nvswitch:ag1)
---
>   nvswitch:ag2: all_gather b group=chip axis=tok order=[0 1] → b.g : {tok:4, d:3} f64 ^  after(chip:ld2)
$ moonlet check wrong.system.moonlet | grep -E 'violations,|  violation '
wrong.system.moonlet: 5 instructions, 0 violations, 0 notes
$ moonlet compare right.system.moonlet wrong.system.moonlet --random 1 | head -1
seed 1: same
$ cd ../../..
```

`moonlet run` does not hang here, because its devices follow the order of the lines ([tools reference](../../docs/tools-reference.md#device-programs)). A program that starts whatever `after` allows can.
