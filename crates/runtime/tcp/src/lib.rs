//! Communication over TCP, with nothing but the standard library. Every device has a connection to every other device.
//!
//! **Only for one computer.** There is no authentication and no encryption: whoever can reach the ports can take part in a
//! run. So only loopback addresses (`127.0.0.1`, `::1`) are accepted. Other users of the same computer can still reach them.
//!
//! # Finding each other
//! Device 0 listens at an address that all devices are given ([`Host`]); the others call [`Tcp::join`]. Each one says which system
//! it runs (the fingerprint), its number, how many devices it expects, and where it listens itself. When all are there,
//! device 0 sends the list of addresses, and the others connect to each other. If anything does not fit, or a device does not
//! appear in time, all devices that are there get an error with the reason.
//!
//! With the list comes a random number for this run, which the others say to each other. A device of another run that connects to one of them
//! by mistake does not know it and is ignored. Device 0 cannot tell: a device of another system that comes to it stops the run.
//!
//! # Whoever started the devices
//! can keep a connection to each of them ([`Caller`], [`Talk`]), to give it inputs and to get results. The caller listens and makes a random
//! [`Key`], which it gives to its devices in another way. Whoever connects without the key is sent away.
//!
//! # Collectives
//! They are those that [`Transport`](moonlet_runtime::Transport) makes of `send` and `recv`: the first device of the group receives the values of the others, one
//! after the other, and sends the result to all of them. Only in `all_to_all`, every pair exchanges its pieces directly.
//! - **Order of summation:** `((x₀ + x₁) + x₂) + …`, in the order of the group, if the line has `order=any`, and otherwise as its `order=` says.
//!   The sum is computed once, so all devices have the same bits.
//! - This is simple and not fast: the first device handles the data of the whole group.
//!
//! # Values
//! They travel as the bytes of their element type ([`Format::encode`](moonlet_runtime::Format::encode)), so a cell of `bf16` takes 2 bytes. Nothing is rounded on the
//! way: to send a number that the type does not have is an error.
//!
//! # Why it does not deadlock
//! A device may have to wait until its message is taken, because a large one does not fit into the buffers of the socket.
//! Within a collective, the first device reads everything before it writes, and the others write before they read. In `all_to_all`, all devices go
//! through the pairs in one order. Between instructions, all devices keep one common order, so the argument of `moonlet_split` holds. No thread is needed.
//!
//! For lines that overlap, two devices have one more connection for every binary over which both communicate
//! ([`Transport::lanes`](moonlet_runtime::Transport::lanes)), and over each of them the same holds. The first connections then only carry the reason of a device that stops.
//! Whoever waits in a lane looks there every 50 ms.
//!
//! # When something goes wrong
//! - Every message carries the name of its instruction. If a device gets the message of another instruction, that is an error.
//! - A device that fails tells the others why ([`Transport::stop`](moonlet_runtime::Transport::stop)). One that dies closes its connections; whoever waits for
//!   it notices, names it, and tells the rest.
//! - **Not noticed:** a device that hangs without ending. The others wait for it, as they would for a long computation.
//! - Programs of different systems are found when the devices meet. A program in another order than its system is only found
//!   if a message shows it, and could make devices wait for each other; `moonlet_split::join` finds it before a run.

mod caller;
mod devices;
mod error;
mod stream;

pub use caller::{Caller, Key, Message, Talk};
pub use devices::{Run, Tcp};
pub use error::TcpError;
pub use stream::Host;

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

