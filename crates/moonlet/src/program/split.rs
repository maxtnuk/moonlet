//! The line that says one level is used as several digits. **Provisional: a proposal that may change** (`docs/spec/provisional.md` 1).
//!
//! The text of this line is defined only in this file. To change it, change [`Split::starts`], [`Split::parse`] and `Display`.

use crate::error::ParseReason;
use crate::parse::{counted, digit, list, name, not, num, read, refuse, text, Res};
use crate::rule::Rule;
use crate::types::{Digit, Name, Part};
use std::fmt;
use winnow::combinator::preceded;
use winnow::prelude::*;

/// `split chip = chip.a:4 × chip.b:2`: the first digit is the most significant (outermost) one of the device number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    pub level: Name,
    /// The count of each digit, most significant first.
    pub parts: Vec<usize>,
}

impl Split {
    pub(crate) fn starts(line: &str) -> bool {
        line.starts_with("split ")
    }

    pub(crate) fn parse(i: &mut &str) -> Res<Split> {
        let (_, level, _) = (text("split "), name("level"), text(" = ")).parse_next(i)?;
        let first = *i;
        if let Some(counts) = old(&level, first) {
            let what = format!("`{level}⟨{}⟩` is not a name for a digit of `{level}`", counts[0]);
            return refuse(first, Rule::F1, ParseReason::Instead { what, help: format!("write `{}`", Split { level, parts: counts }) });
        }
        let mut place = 0;
        let part = |i: &mut &str| {
            let at = *i;
            let Some(part) = Part::new(place) else { return not(at, Rule::F1, "a level can have at most 26 digits, one for each letter".to_string()) };
            let want = Digit { level: level.clone(), part: Some(part) };
            let found = digit(i)?;
            if found != want {
                let what = format!("expected `{want}`, found `{found}`: the digits of `{level}` are named a, b, c and so on, the outermost first");
                return refuse(at, Rule::F1, ParseReason::Instead { what, help: format!("write `{want}`") });
            }
            place += 1;
            preceded(text(":"), num).parse_next(i)
        };
        let parts: Vec<_> = list(" × ", part).parse_next(i)?;
        if parts.len() < 2 {
            return not(first, Rule::F1, "a split needs two or more digits".to_string());
        }
        Ok(Split { level, parts })
    }
}

/// The counts of `chip⟨4⟩ × chip⟨2⟩`, as this line was written until digits had letters.
fn old(level: &Name, digits: &str) -> Option<Vec<usize>> {
    let one = |d: &str| d.strip_prefix(level.as_str()).filter(|s| counted(s) == Some(s))?.trim_matches(['⟨', '⟩']).parse().ok();
    digits.split(" × ").map(one).collect::<Option<Vec<_>>>().filter(|all| Part::new(all.len() - 1).is_some())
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
            write!(f, "{sep}{}:{n}", Digit { level: self.level.clone(), part: Part::new(i) })?;
        }
        Ok(())
    }
}
