//! The devices that a system runs on: as numbers in [`Machine`], and those of all its programs together in `layout`.

mod layout;
mod machine;

pub use layout::Crew;
pub(crate) use layout::Layout;
pub use machine::Machine;
