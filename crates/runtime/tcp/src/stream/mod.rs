//! What goes over one connection, whoever has it: [`devices`](crate::devices) and [`caller`](crate::caller) both use this.
//!
//! - `message`: the format of a message
//! - `connection`: [`Stream`], which reads and writes messages
//! - `host`: [`Host`], where others connect

mod connection;
mod host;
mod message;

pub use connection::Stream;
pub use host::Host;
pub use message::{Fault, Head, Kind};

use crate::TcpError;
use std::net::SocketAddr;

/// The address, if it is one of this computer that others cannot reach.
pub fn local(at: SocketAddr) -> Result<SocketAddr, TcpError> {
    if at.ip().is_loopback() { Ok(at) } else { Err(TcpError::NotLoopback { at }) }
}
