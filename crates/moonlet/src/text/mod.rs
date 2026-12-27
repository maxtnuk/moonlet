//! From text to the IR and back. [`parse`] reads one line, [`reader`] the lines of a file with it, and [`print`] writes. [`mend`] says what
//! to write in place of a line that cannot be read, [`near`] what was probably meant by a name that nobody knows, [`counted`] writes a
//! number with its noun, [`code`](mod@code) marks what is code in a sentence, and [`shapes`] draws those that an error compares.

pub mod code;
pub mod counted;
mod mend;
pub mod near;
pub mod parse;
pub mod print;
pub(crate) mod reader;
pub mod shapes;
