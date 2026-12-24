# Choose the order of the axes of a result

The shape after `->` says what the function returns, and in which order the axes of the result are. In Python, `def conv[…](x: {n, into, row, col}, …) -> {n, row, col, out}:` gives this line of the text:

```text
conv(x : {n, into, row, col}, w : {out, into, a, b}) -> {n, row, col, out}:
```

- **Only the function that is placed gives its result this order.** For one that is called or repeated, it says only which axes there are. Without `->`, the order follows from the last operation.
- If the order is another one, the cells are moved at the end, in a copy. This needs no communication, whatever is divided.
- The cells of a type that cannot be added, such as `nvfp4`, cannot be moved: write `convert` first.
