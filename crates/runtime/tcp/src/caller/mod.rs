//! The program that started the devices, and its connection to each of them. Both sides are here.
//!
//! - `key`: [`Key`], which a device shows
//! - `talk`: [`Talk`], one connection, and the [`Message`]s that go over it
//! - `accept`: [`Caller`], which waits until it has a [`Talk`] with every device

mod accept;
mod key;
mod talk;

pub use accept::Caller;
pub use key::Key;
pub use talk::{Message, Talk};
