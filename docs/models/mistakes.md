# Check a model

`build` shows the mistakes [at the lines of your Python file](../python/mistakes.md). For a text, `moonlet show` does the same: all mistakes at once, with the calls that led to them:

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ moonlet show mistakes.logical.moonlet
mistakes.logical.moonlet:8:19: there is no axis hiden in the left side {tok, hidden}
  | gate = silu(x *[hiden] p.gate)
  |                 ^
  help: did you mean hidden?
  in mlp, called in line 13: y = mlp(x, p)
mistakes.logical.moonlet:9:22: p has no weight upp. It has gate, up, down
  | up = x *[hidden] p.upp
  |                    ^
  help: did you mean up?
  in mlp, called in line 13: y = mlp(x, p)
mistakes.logical.moonlet:14:7: softmax needs more: softmax(x, over=<axis>). The value is {tok, hidden}
  | z = softmax(x)
  |     ^
mistakes.logical.moonlet:15:18: there is no value w
  | return y + z + w
  |                ^
```

The exit code is 0, or 1 if there are mistakes. `moonlet show --text <file>` prints the file in canonical form instead, with its comments. `moonlet check <file>` only looks for mistakes.
