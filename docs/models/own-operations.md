# Use an operation of your own

In Python, [`@op("x{*} -> {*}")` defines an operation](../python/own-operations.md). In the text this is an `op` line. It says which shapes go in and come out, and not what is computed:

```console
$ cp -r crates/frontend/logical/examples models && cd models
$ cat own.logical.moonlet
op gelu x{*} -> {*}
op bottom_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over

least(x : {tok:8, h:4}):
  v, i = bottom_k(gelu(x), over=h, k=low:2)
  return v, i
$ moonlet show own.logical.moonlet
op bottom_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over
op gelu x{*} → {*}

least(x : {tok:8, h:4} f32):
  v_gelu = gelu(x)
  v, i = bottom_k(v_gelu, over=h, k=low:2)
  return v, i
```

- It is the line of a plan ([SPEC 1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)), and `moonlet compile` writes it there too. In a model, `->` and `<=` can stand for `→` and `≤`. The blanks have to be as shown.
- The line does not say which cells come first. That is up to the program that computes it: [`sort` of the example](../../examples/sort-top-k) has the smallest first, `[2, 9, 5]` → `[2, 5, 9]`.
- The call follows from the line: the values in order, then axes and numbers by name, `k=low:2` for a new axis, and a name on the left for each result.
- `whole over` says that a device needs all of the axis. The compiler stops if it is divided.
- `linear x` says that `x` can be a partial sum. The compiler does not use this: it completes every sum before it is read. It is for plans that are written by hand.
- The line stands outside of functions, before or after them. Its name cannot be that of a function or of an instruction that there is already.
- To run the result, a device program must [compute the operation](../extending/instruction.md).
