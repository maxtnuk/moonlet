//! The passes of [`crate::Pipeline::standard`]: `divide` makes a [`crate::Divided`] of the logical program, `locate` and `loops` add to
//! it, and `lower` writes the system from it.
//!
//! The rest is what they need: `links` says what joins the devices, `groups` which devices compute a layer, `blame` which lines of
//! the placement are the reason of a mistake, and `jobs` does independent work on several threads.

mod blame;
pub(crate) mod divide;
pub(crate) mod divided;
mod groups;
mod jobs;
mod links;
pub(crate) mod locate;
pub(crate) mod loops;
pub(crate) mod lower;

