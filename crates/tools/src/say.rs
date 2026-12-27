//! Where an answer goes that is there as text and as JSON.

use crate::command::Opt;
use std::fmt::Arguments;

pub const JSON: &str = "--json";
pub const OPTION: Opt = Opt::flag(JSON, "the answer as JSON on standard output, and the text for people on standard error");

/// With `--json`, standard output has nothing but the JSON, so that another program can read it.
#[derive(Debug, Default, Clone, Copy)]
pub struct Say {
    pub json: bool,
}

impl Say {
    pub fn line(&self, text: Arguments) {
        if self.json { eprintln!("{text}") } else { println!("{text}") }
    }

    /// The JSON is made only if somebody wants it.
    pub fn json(&self, of: impl FnOnce() -> String) {
        if self.json {
            println!("{}", of());
        }
    }
}

/// `println!` for people: `say!(self.say, "{file}: …")`.
macro_rules! say {
    ($to:expr) => { $to.line(format_args!("")) };
    ($to:expr, $($t:tt)*) => { $to.line(format_args!($($t)*)) };
}
pub(crate) use say;
