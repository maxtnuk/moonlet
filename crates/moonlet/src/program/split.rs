//! The line that says one level is used as several digits. **Provisional: a proposal that may change** (`SPEC.md` 1.3).
//!
//! The text of this line is defined only in this file. To change it, change [`Split::starts`], [`Split::parse`] and `Display`.

use crate::error::ParseReason;
use crate::parse::{digit, list, name, not, read, text, Res};
use crate::rule::Rule;
use crate::types::{Digit, Name};
use std::fmt;
use winnow::prelude::*;

/// `split chip = chip⟨4⟩ × chip⟨2⟩`: the first digit is the most significant (outermost) one of the device number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    /// The level that is split.
    pub level: Name,
    /// The n of each digit `⟨n⟩`, most significant first.
    pub parts: Vec<usize>,
}

impl Split {
    /// Whether a line at the start of the program has this form.
    pub(crate) fn starts(line: &str) -> bool {
        line.starts_with("split ")
    }

    pub(crate) fn parse(i: &mut &str) -> Res<Split> {
        let (_, level, _) = (text("split "), name("level"), text(" = ")).parse_next(i)?;
        let first = *i;
        let part = |i: &mut &str| {
            let at = *i;
            match digit(i)? {
                Digit { level: l, part: Some(n) } if l == level => Ok(n),
                d => not(at, Rule::F1, format!("expected {level}⟨n⟩, found {d}")),
            }
        };
        let parts: Vec<_> = list(" × ", part).parse_next(i)?;
        if parts.len() < 2 {
            return not(first, Rule::F1, "a split needs two or more digits".to_string());
        }
        Ok(Split { level, parts })
    }
}

impl std::str::FromStr for Split {
    type Err = ParseReason;
    fn from_str(line: &str) -> Result<Split, ParseReason> {
        read(line, Split::parse).map_err(|e| e.reason)
    }
}

impl fmt::Display for Split {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "split {} = ", self.level)?;
        for (i, n) in self.parts.iter().enumerate() {
            let sep = if i > 0 { " × " } else { "" };
            write!(f, "{sep}{}", Digit { level: self.level.clone(), part: Some(*n) })?;
        }
        Ok(())
    }
}
