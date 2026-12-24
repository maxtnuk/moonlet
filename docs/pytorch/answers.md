# The answers of moonlet follow

[`moonlet follow`](../commands/follow.md) compares the logs of a PyTorch program with a plan. It says one of four things, and with `matches` sometimes a condition.

- **Exit code.** 0 for `matches`, 1 for `matches` with a condition, `different`, `looks equal` and `unclear`, and 2 for wrong usage or a file that cannot be opened.
- **`matches`** means that every rank computed its result as the system says, and that the ranks did the communication of the system and no other. An exchange can be of another kind if every rank gets the same from it, such as an `all_gather` and a sum for an `all_reduce`. A note then says which one, and how many bytes more or less that is ([more](../../crates/compiler/follow/README.md#an-exchange-of-another-kind)). Collectives in groups of one rank do not count. A `note` is no mistake.
- **A condition** `if f is what g computes` is there if the program said with [`ops=`](function.md) that its function `g` stands for the instruction `f`. The inside of `g` is not compared, and `--inputs` does not change that.
- **The condition** `if the inputs have the cells that …` is there until the cells are compared: the log alone does not show whether a piece is the right one. If the run does not say which piece a rank has, it is taken for that of the system, and a note names these inputs. Two ranks that both have the first piece are seen only with `--inputs`.
- **`different`** is only said if there is evidence, such as a cell that differs or an exchange that is left out. An operation that the plan does not have is none.
- **`looks equal`** means that something was not understood, and that the results have the same cells for a few sets of small random inputs. That is no proof: a very small eps does not show. Large tensors are not computed, nor a run that reads a number of an input with `.item()`. A log does not show `.tolist()`, so a program that decides something with it can be judged wrongly.
- **The number of exchanges** is compared if it is not known what they exchange. If a rank sends fewer cells and fewer bytes than the system says, the answer is `different`.
- **Order of sums.** A log does not say in which order a library adds. If the system promises one, there is a note.
