# Read the answer of a comparison

```text
answer = plan.follow("run", inputs="inputs")
print(answer)
assert answer
```

`plan.follow` compares a recording with a plan. `print` shows the answer in the first line, and below it which ranks, and where in your file, as [in this example](../pytorch.md). `assert` lets only the first of these pass:

| `answer.kind` | What it means | `assert` |
|---|---|---|
| `matches` | Each rank computed what the plan says, with the communication of the plan | passes |
| `matches if` | The same, but on a condition: the numbers of the inputs, or a function that nobody has compared | fails |
| `different` | There is evidence that a rank does something else | fails |
| `looks equal` | Something is not known, or not done as in the plan. With a few random inputs the results are the same, which is no proof | fails |
| `unclear` | It cannot say, and names the reason. Your program can still be right | fails |

A right program is sometimes `different` too: [how often](../benchmarks/mistakes.md).

A program can read the same from the `Answer`:

- **`answer.problems`** has what differs or is not known. Each has a `message`, the `ranks`, and as `place` the `file` and `line` of your program, or `None`.
- **`answer.help`** says how to repair it, with what to do first, if that can be said for sure.
- **`answer.conditions`** and **`answer.notes`** are tuples of texts.

Without a recording, or without an input, it raises an error. The command [`moonlet follow`](../commands/follow.md) gives the same answers in a terminal.

## After matches with a condition

- **`if the inputs have the cells that …`:** a recording alone does not show whether a rank has the right piece of a weight. [`inputs=`](weights.md) compares them.
- **``if `f` is what `g` computes``:** the program said with [`ops=`](function.md) that its function `g` stands for `f`. Compare that function alone. `inputs=` does not change this condition.

A `note` is no mistake: it says, for example, that an exchange was done in [another way](other-exchanges.md#an-exchange-of-another-kind), or that there was a [`broadcast`](broadcast.md) more.

**``the `order=` of … is not checked``:** the plan fixes the order in which the parts of the ranks are added, and a recording does not show it. Only the last digits can depend on it.

## After different

If the answer ends with a `help`, do that first. Otherwise look at the first line that is named, and at those before it: the mistake can be some lines earlier. [Four mistakes](../examples.md#mistakes-that-people-reported) have a page each, with the repair. Evidence is a cell of a result that differs, another shape, an exchange that is missing or that the plan does not have, or a wrong number. For a wrong cell of the result, the line is that of the call, and not that of the mistake. An operation that the plan does not have is no evidence by itself.

If your code is right and the plan is not what you meant, change the model or the placement. On [the page of the plan](../plan/page.md), a click on a value says why a line is there.

## After looks equal or unclear

The line that is named need not be wrong. It is where the comparison stopped.

- **Write the model as your code computes it.** If the code has `x @ (a + b)` and the model `dot(x, a, over=hidden) + dot(x, b, over=hidden)`, the answer is `looks equal`, and names the `all_reduce` after it. With `dot(x, a + b, over=hidden)` in the model, it is `matches`. Then make the plan again.
- **Write the step in your code in a form that is known.** Here is [the list](known.md).
- **Take a function for one instruction** if it computes the same in [quite another form](function.md).
- **Name the inputs and their axes,** if the answer [asks for that](names.md).
- **Call an exchange on `y.contiguous()`,** if the answer says that a tensor is not contiguous. [Without it](exchanges.md#tensors-that-are-not-contiguous), the numbers can be wrong.

There are [more reasons for an unclear answer](unclear.md).

`looks equal` does not see a very small eps. A recording does not show `.tolist()`, so a program that decides something with it can be judged wrongly.

How much each answer proves: [What an answer proves](proof.md).

Next: [Check the pieces of the weights](weights.md).
