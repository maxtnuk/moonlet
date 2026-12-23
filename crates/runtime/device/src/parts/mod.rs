//! What `moonlet split` has written, for all devices.
//!
//! - `folder`: reads and writes the files
//! - `read`: [`Parts`], what they say
//! - `sizes`: the sizes that are known when a run starts, which [`generated`](crate::generated) code looks for too

mod folder;
mod read;
mod sizes;

pub use folder::{read_folder, write_folder};
pub use read::{Parts, Planned};
pub(crate) use sizes::{sized, Found};
pub use sizes::Bounds;
