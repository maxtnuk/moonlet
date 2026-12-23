//! Reads the files of a run folder line by line. Reading is strict, as in `moonlet`: text that is not in canonical form is an error.

use crate::{Error, Fingerprint, MachineError};
use moonlet::{Name, ParseError, ParseReason};
use std::fmt::Display;

pub(super) fn levels(s: &str) -> Result<Vec<(Name, usize)>, ParseReason> {
    s.split(", ").map(level).collect()
}

fn level(s: &str) -> Result<(Name, usize), ParseReason> {
    let l = s.split_once(" × ").and_then(|(l, n)| Some((Name::new(l)?, n.parse().ok()?)));
    l.ok_or_else(|| form(format!("expected '<level> × <count>', found '{s}'")))
}

pub(super) fn form(reason: impl Into<String>) -> ParseReason {
    ParseReason::Form(reason.into())
}

/// Levels that are written well, but do not make a machine.
pub(super) fn misfit(e: MachineError) -> ParseReason {
    form(e.to_string())
}

/// Consumes lines from the front.
pub(super) struct Cursor<'a> {
    lines: std::str::Lines<'a>,
    /// Number of the line last read (from 1).
    pub(super) at: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn next(&mut self) -> Result<&'a str, ParseReason> {
        self.at += 1;
        self.lines.next().ok_or_else(|| form("the text ends too early"))
    }

    /// The lines inside of the last one, without the indentation of that one.
    pub(super) fn inside(&self) -> impl Iterator<Item = &'a str> + use<'a> {
        self.lines.clone().map_while(|l| l.strip_prefix("  ").filter(|l| l.starts_with("  ")))
    }

    pub(super) fn after(&mut self, start: &str) -> Result<&'a str, ParseReason> {
        self.next()?.strip_prefix(start).ok_or_else(|| form(format!("expected a line that starts with '{start}'")))
    }

    pub(super) fn exact(&mut self, want: &str) -> Result<(), ParseReason> {
        if self.next()? == want { Ok(()) } else { Err(form(format!("expected '{want}'"))) }
    }

    pub(super) fn fingerprint(&mut self) -> Result<Fingerprint, ParseReason> {
        self.after("source ")?.parse().map_err(|e: Error| form(e.to_string()))
    }

    /// Reads with `item`, which may be lenient about spacing, and then compares with the canonical text.
    pub(super) fn read<T: Display>(file: &str, text: &str, item: impl FnOnce(&mut Cursor) -> Result<T, ParseReason>) -> Result<T, ParseError> {
        let fail = |line, reason| ParseError { file: file.to_string(), line, column: 0, reason, rule: None };
        let mut c = Cursor { lines: text.lines(), at: 0 };
        let x = item(&mut c).map_err(|e| fail(c.at, e))?;
        let canonical = x.to_string();
        if canonical != text {
            let same = canonical.split('\n').zip(text.split('\n')).take_while(|(a, b)| a == b).count();
            let want = canonical.split('\n').nth(same).unwrap_or("");
            return Err(fail(same + 1, form(format!("the canonical form has '{want}' here"))));
        }
        Ok(x)
    }
}
