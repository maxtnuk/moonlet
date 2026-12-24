# Exchanges and their order

What [`moonlet follow`](../commands/follow.md) looks at when ranks send something to each other.

- **Padded axes.** The ranks can have pieces of several sizes, or pad them to one size. A sum over the padding needs it to be 0.
- **Messages.** `dist.send`, `isend`, `recv`, `irecv` and `batch_isend_irecv` are paired in their order, and compared with the `send` lines. If their tags are in another order, or a `recv` takes messages from any rank, the answer is `unclear`. A `send` of the system that nobody does, a message without a receiver, and a `recv` of another size are `different`. A message that the system does not have is named, and the answer is then not `matches`.
- **Order.** Ranks that begin two exchanges in different orders are `different`, even if this run went well: with some libraries they wait for each other for ever. If all ranks have the same order and the system has another one, that is a note.
- **`wait()`.** A result that is used before it, and a tensor that is written before it, are `different`. If the program finds out in another way whether a collective is done, such as with `is_completed()`, the answer is `unclear`.
