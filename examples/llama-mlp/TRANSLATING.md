# Translating a module

Instructions for whoever writes the `.logical.moonlet` file of a PyTorch module, a person or an agent. [README.md](README.md) has a finished example, and the [reference](../../crates/frontend/logical/README.md) has all operations.

**Look at**

1. `forward`, and every function that it calls. Take only the branches that these settings use, and write down which settings those are.
2. The names and shapes in `state_dict()`. `nn.Linear` keeps {out, in}, and may have a bias.
3. The axes. Give each a name for what it means, not for its place. Follow them through every `view` and `transpose`: with names, most of these disappear.
4. Constants, element types and conversions, such as the `eps` of a norm or a softmax in `float32`.

**Write** one line for each step, in the order of `forward`, with its names. If there is no operation for something, stop and say which line it is. Do not replace it by something similar.

**Check**

1. Make a small module with random weights. Give every axis another size: a square weight that is transposed by mistake fits, and one that is not square fails.
2. Save the weights, an input and the result. Do not take ones or zeros, with which many wrong models are right.
3. `moonlet logical` must accept the file. Run it on one chip and compare shape and values, as in [step 2](README.md#2-the-same-as-a-model). For `float32`, a difference of about 1e-6 of the largest cell is rounding.
4. See the check fail: exchange two weights in the file, and compare again. Then undo it.
5. If values differ, let both sides return an earlier step, until the first one that differs is found. Do not raise the tolerance.

**Report** the file, the largest difference, the settings that it holds for, and what was left out: dropout, caches, other branches.
