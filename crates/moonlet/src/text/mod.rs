//! From text to the IR and back. [`parse`] reads one line, [`reader`] the lines of a file with it, and [`print`] writes. [`near`] says what
//! was probably meant by a name that nobody knows.

pub mod near;
pub mod parse;
pub mod print;
pub(crate) mod reader;
