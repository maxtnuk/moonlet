//! The command `moonlet`. What it can do is the table [`command::GROUPS`]; `moonlet --help` prints it.
//!
//! The exit code is 1 if a rule is broken or a text cannot be read, and 2 for wrong usage or file errors. It is the same if the reader of the
//! output closes it early, as `head -1` does.

// in all modules, output that nobody reads any more is no error; see `moonlet_device::output`
#[macro_use(print, println, eprintln)]
extern crate moonlet_device;

mod bundle;
mod command;
mod error;
mod model;
mod show;
mod text;
mod trial;
mod why;

use crate::error::Error;
use moonlet_cpu::Cpu;
use std::path::Path;

fn read(p: impl AsRef<Path>) -> Result<String, Error> {
    std::fs::read_to_string(&p).map_err(Error::io(p.as_ref()))
}

/// A mistake in the content is printed and gives exit code 1.
fn or_print<T>(r: Result<T, Error>) -> Option<T> {
    r.map_err(|e| eprintln!("{e}")).ok()
}

fn main() -> std::process::ExitCode {
    // a program that keeps its devices gives them their inputs itself, and nothing is written
    if std::env::args().nth(1).as_deref() == Some("run") && std::env::args().any(|a| a == moonlet_device::CALLER) {
        return moonlet_device::interpret(&Cpu);
    }
    command::main(std::env::args().skip(1).collect())
}
