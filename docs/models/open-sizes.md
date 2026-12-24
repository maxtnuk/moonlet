# Leave a size open

`dim tok: ..4096` gives only an upper bound, and the model is compiled once for all sizes up to it. The size is found in the inputs when the program starts. `moonlet run` uses only the memory that this size needs, and refuses larger inputs.

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat open.logical.moonlet
dim tok: ..4096, hidden:64, vocab:1000

logits(x : {tok, hidden}, w : {hidden, vocab}):
  return softmax(x *[hidden] w, over=vocab)
$ moonlet show open.logical.moonlet
dim tok:..4096

logits(x : {tok, hidden:64} f32, w : {hidden:64, vocab:1000} f32):
  dot = x ·[hidden] w
  logits = softmax over vocab (dot)
  return logits
```

Weights in `params` cannot have such an axis, because they are the same in every run. Neither can it be the axis of a `repeat`, be taken apart or put together with others, or be read at one entry.
