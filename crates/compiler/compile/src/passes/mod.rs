//! The passes of [`crate::Pipeline::standard`]: `divide` makes a [`crate::Divided`] of the logical program, and `lower`
//! writes the system from it.
//!
//! The rest is what they need: `links` says what joins the devices, `settle` which devices have a value, `groups` what a group of
//! devices is called, and `jobs` does independent work on several threads.

pub(crate) mod divide;
pub(crate) mod divided;
mod groups;
mod jobs;
mod links;
pub(crate) mod lower;
mod settle;
