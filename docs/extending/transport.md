# Write a transport

A *transport* is a way to communicate. It is a crate that implements [`moonlet_runtime::Transport`](../../crates/runtime/runtime/src/exchange/transport.rs). It has to have `send`, `recv` and `stop`, and can override the others if it has something faster. A library that does not promise an order of adding belongs in `all_reduce`, which is used for `order=any`; `all_reduce_in` keeps the order of the text. The command-line tool always uses `moonlet-tcp`, and there is no option to choose yet.
