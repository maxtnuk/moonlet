//! What devices give each other.
//!
//! - `transport`: [`Transport`], how a value gets to another device
//! - `lanes`: [`Lanes`], several transports that do not wait for each other
//! - `meeting`: [`Exchange`], what a collective instruction sends and receives
//! - `record`: [`Record`] and [`Replay`], one device without the others

mod lanes;
mod meeting;
mod record;
mod transport;

pub(crate) use lanes::Net;
pub use lanes::{Lane, Lanes};
pub use meeting::{standard_exchange, Exchange, Meeting};
pub use record::{Record, Replay};
pub use transport::{Call, Transport};
