//! What a text names and only a trait knows: element types ([`dtype`]) and kinds of memory ([`memory`]). Both are kept in a [`table`] by name.

pub mod dtype;
pub mod memory;
pub(crate) mod table;
