//! What is printed for the mistakes in a file.

use crate::error::Error;
use moonlet_logical::Problem;

/// More mistakes than this are only counted.
const SHOWN: usize = 20;

/// All of them as one error.
pub fn mistakes(all: &[Problem], file: &str, text: &str) -> Error {
    Error::Mistakes { shown: show(all, file, text) }
}

/// What to print for them.
pub fn show(all: &[Problem], file: &str, text: &str) -> String {
    show_all(all, |p| p.show(file, text))
}

pub fn show_all<T>(all: &[T], one: impl Fn(&T) -> String) -> String {
    let mut s: String = all.iter().take(SHOWN).map(one).collect();
    if all.len() > SHOWN {
        s += &format!("{} more are not shown\n", all.len() - SHOWN);
    }
    s.trim_end().to_string()
}
