//! `print!`, `println!` and `eprintln!` for this crate and the command-line tool, in the place of those of the standard library.
//!
//! Those panic if whoever reads the output has closed it, as in `moonlet compile … | head -1`. These go on without output: the
//! files of a run are still written, and the exit code says what it always says. Any other failure, such as a full disk, is still
//! a panic, which ends the program with an error.

use std::fmt::Arguments;
use std::io::{self, ErrorKind, Write};

pub use crate::launch::{run_all, say_imitated};

fn checked(done: io::Result<()>, to: &str) {
    match done {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => panic!("failed printing to {to}: {e}"),
        _ => {}
    }
}

pub fn out(text: Arguments) {
    checked(std::io::stdout().write_fmt(text), "stdout");
}

/// Written at once: standard error has no buffer, so the parts of a text would mix with those of other devices.
pub fn err(text: Arguments) {
    checked(std::io::stderr().write_all(text.to_string().as_bytes()), "stderr");
}

#[doc(hidden)]
#[macro_export]
macro_rules! print {
    ($($t:tt)*) => { $crate::output::out(format_args!($($t)*)) };
}

#[doc(hidden)]
#[macro_export]
macro_rules! println {
    () => { $crate::output::out(format_args!("\n")) };
    ($($t:tt)*) => { $crate::output::out(format_args!("{}\n", format_args!($($t)*))) };
}

#[doc(hidden)]
#[macro_export]
macro_rules! eprintln {
    ($($t:tt)*) => { $crate::output::err(format_args!("{}\n", format_args!($($t)*))) };
}
