# Extending

You can add an instruction, an element type, a kind of device, a transport or a compiler pass without changing a crate of Moonlet. Mostly you copy an example, a crate of its own, and change it:

| You want to add | Page | Example | Does the `moonlet` command know it? |
|---|---|---|---|
| an instruction that every device computes alone | [An instruction](extending/instruction.md) | [`sort-top-k`](../examples/sort-top-k) | it checks and splits it; to run it, give it your device program |
| the rules for dividing such an instruction | [What a definition says](extending/definition.md) | [`conv-2-chips`](../examples/conv-2-chips.system.moonlet) | yes |
| an instruction that communicates | [A communication instruction](extending/communication.md) | [`reduce-scatter`](../examples/reduce-scatter) | no, use it from Rust |
| an element type | [An element type](extending/element-type.md) | [`nvfp4`](../examples/nvfp4) | no, use it from Rust |
| a kind of memory | [A kind of memory](extending/memory-kind.md) | in the documentation of `moonlet::memory` | no, use it from Rust |
| another kind of device | [A backend](extending/backend.md) | [`cuda`](../examples/cuda/src/lib.rs) | yes, with `--device-program` |
| a device that keeps values in its own memory | [A backend with memory of its own](extending/device.md) | [`f32-memory`](../examples/f32-memory) | yes, with `--device-program` |
| another way to communicate | [A transport](extending/transport.md) | [`moonlet-tcp`](../crates/runtime/tcp) | no |
| a step of the compiler | [A compiler pass](extending/pass.md) | [`drop-unread`](../examples/drop-unread) | no, use it from Rust |

To read, check or write plans in a program of your own, see [Moonlet as a library](extending/library.md). To change Moonlet itself, start with [The crates](extending/crates.md).

A model that only needs a formula of its own does not need any of this: write a [function](models/own-operations.md).
