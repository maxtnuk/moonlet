//! A file with its text, for messages that show a line of it.

use crate::error::Error;
use crate::read;
use moonlet_compile::Placement;
use moonlet_logical::Problem;

/// More mistakes than this are only counted.
const SHOWN: usize = 20;

/// A file as it was read.
pub struct TextFile {
    pub name: String,
    pub text: String,
}

impl TextFile {
    pub fn read(name: String) -> Result<TextFile, Error> {
        Ok(TextFile { text: read(&name)?, name })
    }

    /// What it says, if it is a placement.
    pub fn placement(&self) -> Result<Placement, Error> {
        Placement::parse(&self.text).map_err(|all| self.mistakes(&all))
    }

    /// All mistakes in it as one error.
    pub fn mistakes(&self, all: &[Problem]) -> Error {
        Error::Mistakes { count: all.len(), shown: self.show(all) }
    }

    /// What to print for them.
    pub fn show(&self, all: &[Problem]) -> String {
        show_all(all, |p| p.show(&self.name, &self.text))
    }
}

pub fn show_all<T>(all: &[T], one: impl Fn(&T) -> String) -> String {
    let mut s: String = all.iter().take(SHOWN).map(one).collect();
    if all.len() > SHOWN {
        s += &format!("{} more are not shown\n", all.len() - SHOWN);
    }
    s.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(2 => "0\n1"; "all, without the last newline")]
    #[test_case(20 => matches s if s.ends_with("19"); "as many as are shown")]
    #[test_case(23 => matches s if s.ends_with("19\n3 more are not shown"); "the others are counted")]
    fn many_mistakes(n: usize) -> String {
        show_all(&(0..n).collect::<Vec<_>>(), |k| format!("{k}\n"))
    }
}
