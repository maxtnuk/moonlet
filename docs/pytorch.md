# Check a PyTorch layer, step by step

A layer runs on two processes with `torch.distributed`, and each has half of the weights. `plan.follow` says whether this is right, and names the line if not. For a layer that forgot to add up, it prints:

<!-- run:
cp -r examples/llama-mlp my-layer && cd my-layer
python check_run.py run/no-reduce
-->
```console
different
  rank 0 1, distributed.py:19: `mlp.p` is used at distributed.py:34 before the ranks added up their parts
    note: the run never does this `all_reduce`, which is `nvswitch:ar1` in the plan
  help: add up what distributed.py:19 makes with an `all_reduce` over the ranks [0, 1], before distributed.py:34 uses it
```

`mlp.p` is a rank's part of the sum `mlp`. `plan.follow` finds, for example, a sum over the ranks that is missing or done twice, pieces that are joined in the wrong order, and a result that is used before `wait()`. PyTorch gives no error for any of these.

These lines do it. The plan says how the layer is meant to be divided, and is shown below. `run` is a folder that the program wrote:

```python
    plan = placement.compile()
    answer = plan.follow(run, inputs="inputs")
    print(answer)
    show(run, "layer.html")
    sys.exit(not answer)  # 0 only if it matches
```

## What you write

This is the layer, in `distributed.py`. Each process, a *rank*, has half of every weight, cut along `ffn`:

```python
def mlp(x, gate, up, down, reduce):
    wide = F.silu(F.linear(x, gate)) * F.linear(x, up)
    y = F.linear(wide, down)
    if reduce:
        dist.all_reduce(y)
    return y
```

**1. The model** says what the layer computes on one device, with a name for each axis. `dot(x, gate, over=hidden)` is what `F.linear(x, gate)` computes. This is from [`plan.py`](../examples/llama-mlp/plan.py):

```python
from moonlet.model import Model
from moonlet.ops import dot, silu
from moonlet.placement import Placement
from moonlet.topology import Topology


def mlp[tok, hidden, ffn](
    x: {tok, hidden},
    gate: {ffn, hidden},
    up: {ffn, hidden},
    down: {hidden, ffn},
) -> {tok, hidden}:
    wide = silu(dot(x, gate, over=hidden)) * dot(x, up, over=hidden)
    return dot(wide, down, over=ffn)
```

**2. The devices and the placement.** The sizes are those of the whole layer. `{"chip": "ffn"}` gives each chip a piece of `ffn`, and the first chip is rank 0. `chip` and `nvswitch` are only names:

```python
model = Model(mlp, {"tok": 6, "hidden": 4, "ffn": 16})
chips = Topology("chip").group("node", 2, "nvswitch")
placement = Placement(model, chips, {"chip": "ffn"})
```

`placement.compile()` makes the plan, and `plan.show("plan.html")` draws it.

**3. The recording.** Your program runs once, with a `Recorder` around one call of the layer:

```python
with torch.no_grad(), Recorder(folder, cells=True) as rec:
    y = rec.call(mlp, x, gate, up, down, reduce=folder != "run/no-reduce")
```

The numbers in a tensor are called its *cells* on these pages. `cells=True` also saves those of the inputs. [`compare_itself.py`](../examples/llama-mlp/compare_itself.py) is a whole program, from `init_process_group` to the answer.

**4. The comparison.** `plan.follow` gets the folder of the recording, and the whole weights: a folder with a file for each, or a dictionary of arrays. It needs no PyTorch. In a test, one line does:

```text
assert plan.follow("run/right", inputs="inputs")
```

Only `matches` passes. `looks equal`, and `matches` with a condition, are no proof and fail. [A test for every change](pytorch/ci.md) has the lines around it.

## What happens

A [plan](plan.md) says which piece of each value a device has, and where the devices communicate. Here that is one `all_reduce` at the end, called `nvswitch:ar1`: each chip has only a part of the last sum.

`plan.follow` then compares each operation of each rank with the plan. This is the run without the `all_reduce`:

![Each torch call in the recording has its line in the plan, up to the last one: nothing in the recording does the all_reduce. The answer is "different", and names the line of the program.](images/follow.svg)

The run by itself, [without the plan](pytorch/page.md), is a page too. `show` writes it:

<!-- page: layer.html at step 5 -->
![Both ranks do the same five steps, and then return their results. No rank sends anything. The pieces of the weights have a question mark.](images/recording.svg)

At **step 5** each rank makes its result with `aten::mm`, and nothing follows: no rank sends anything.

The page finds nothing wrong, and the question marks say why: this recording does not say which cells of the weights a rank has. The plan does.

With the `all_reduce`, it prints `matches` and ends with 0, so a script that goes on only then says `passed`:

<!-- run: python check_run.py run/right && echo passed -->
```console
matches
passed
```

## With your own layer

In this order:

| | Step | Page |
|---|---|---|
| 1 | write the model, and see that it computes what the layer does | [Write your PyTorch layer as a model](pytorch/model.md) |
| 2 | write the devices and the placement as above. For attention, or two axes in one | [Tensor parallel attention, as PyTorch divides it](pytorch/attention.md) |
| 3 | record a function or an `nn.Module`, with the names of step 4 | [Record a run](pytorch/record.md) |
| 4 | say which tensor is which input, if the names differ | [Name the inputs and weights](pytorch/names.md) |
| 5 | compare the run with the plan, and understand what the answer says | [Read the answer of a comparison](pytorch/answers.md) |
| 6 | see whether each rank has the right piece of the weights | [Check the pieces of the weights](pytorch/weights.md) |
| 7 | check it for more ranks than you have devices | [Check without the devices](pytorch/dry-run.md) |
| 8 | run it on every change | [Check every change in CI](pytorch/ci.md) |

If an answer sends you further, or a layer has something special: [More about PyTorch](advanced/pytorch.md).

What the check cannot see, such as a wrong kernel or a branch that did not run, is in [Limits of a comparison](limits/pytorch.md#what-no-answer-shows).

Try it: `cd examples/llama-mlp && python check_run.py run/no-reduce`, [the whole file](../examples/llama-mlp/check_run.py)
