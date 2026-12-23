//! Small helpers that several crates of Moonlet share.
//!
//! Nothing here knows about the types of Moonlet: what is about one of them is a method of it. Each module is one topic, [`json`] for what
//! the commands print for other programs, and [`text`] for what they print for people.

pub mod json;
pub mod text;
