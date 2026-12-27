# More about PyTorch

[Check a PyTorch layer, step by step](../pytorch.md) is enough for most layers. Read these pages if a layer has something special, or if an answer sends you there.

| You want to know | Read |
|---|---|
| how to divide attention, or two axes in one | [Tensor parallel attention, as PyTorch divides it](../pytorch/attention.md) |
| how to run the check on every change | [Check every change in CI](../pytorch/ci.md) |
| what may be sent, and in which order | [Exchanges and their order](../pytorch/exchanges.md) |
| which other exchanges are right too | [Other exchanges than in the plan](../pytorch/other-exchanges.md) |
| what is right if one rank reads and hands out | [Inputs that one rank reads](../pytorch/broadcast.md) |
| what a rank may do with padding | [Pieces of several sizes](../pytorch/padding.md) |
| how to compare around a function that the model computes in another way | [Compare around a function: `ops=`](../pytorch/function.md) |
| how much you can rely on an answer | [What an answer proves](../pytorch/proof.md) |
| what is done with a step that is not known | [Results that are computed cell by cell](../pytorch/cells.md) |
| why an answer is `unclear` | [Reasons for an unclear answer](../pytorch/unclear.md) |
| which operations are known | [PyTorch operations that are known](../pytorch/known.md) |
| what is in a recording | [Format of a recording](../pytorch/recording.md) |
