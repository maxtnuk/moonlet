//! What devices give each other.
//!
//! - `transport`: [`Transport`], how a value gets to another device
//! - `meeting`: [`Exchange`], what a collective instruction sends and receives
//! - `record`: [`Record`] and [`Replay`], one device without the others

mod meeting;
mod record;
mod transport;

pub use meeting::{standard_exchange, Exchange, Meeting};
pub use record::{Record, Replay};
pub use transport::{Call, Transport};
