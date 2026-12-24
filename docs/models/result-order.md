# Choose the order of the axes of a result

A head can say what the function returns, and in which order the axes of the result are:

```text
conv(x : {n, in, row, col}, w : {out, in, a, b}) -> {n, out, row, col}:
```

- **Only the function that is placed gives its result this order.** For one that is called or repeated, the head says only which axes there are. Without a head, the order follows from the last operation.
- If the order is another one, the cells are moved at the end, in a copy. This needs no communication, whatever is divided.
- The cells of a type that cannot be added, such as `nvfp4`, cannot be moved: write `convert` first.
