//! The devices of a run, which find each other and exchange values.
//!
//! - `hello`: what a device says about itself when it connects to another one
//! - `meet`: [`Host::meet`](crate::Host::meet) and [`Tcp::join`], which use that until everybody has a [`Tcp`]
//! - `tcp`: [`Tcp`], the [`Transport`](moonlet_runtime::Transport) of a device

mod hello;
mod meet;
mod tcp;

pub use meet::Run;
pub use tcp::Tcp;
