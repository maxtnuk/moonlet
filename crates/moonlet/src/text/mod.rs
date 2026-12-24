//! From text to the IR and back. [`parse`] reads one line, [`reader`] the lines of a file with it, and [`print`] writes. [`near`] says what
//! was probably meant by a name that nobody knows, and [`counted`] writes a number with its noun.

pub mod counted;
pub mod near;
pub mod parse;
pub mod print;
pub(crate) mod reader;
