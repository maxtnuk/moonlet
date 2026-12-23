//! Errors and warnings, and how they are shown.

use crate::syntax::Pos;
use moonlet::Name;
use std::fmt::Write;

/// Reading and checking stop after this many problems.
pub const MAX_PROBLEMS: usize = 100;

/// One mistake, or one thing that is probably a mistake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// A warning does not stop anything.
    pub warning: bool,
    pub pos: Pos,
    pub message: String,
    /// How to repair it.
    pub help: Vec<String>,
    /// The calls that led here, innermost first: the function called, and where.
    pub calls: Vec<(String, Pos)>,
}

/// Where a [`Pos`] is in a text, for programs that show problems in their own way. All numbers count characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    /// From 1.
    pub line: usize,
    /// From 1.
    pub column: usize,
    /// Of the name or number that begins there. It is 1 for a sign, and 0 at the end of a line.
    pub length: usize,
}

impl Pos {
    /// `text` is what was read. `None` for [`Pos::NONE`].
    pub fn place(self, text: &str) -> Option<Place> {
        let (line, column, all) = place(text, self.byte()?);
        let rest = || all.chars().skip(column - 1);
        let length = rest().take_while(|c| Name::allows(*c)).count().max(rest().take(1).count());
        Some(Place { line, column, length })
    }
    /// The number of the line and what it says, as messages show it. `None` for [`Pos::NONE`].
    pub fn line(self, text: &str) -> Option<(usize, String)> {
        let (n, column, line) = place(text, self.byte()?);
        Some((n, window(line, column).0))
    }
}

/// The longest part of a source line that is shown, in characters.
const WIDTH: usize = 120;

/// Line and column from 1, in characters, and the line.
fn place(text: &str, byte: usize) -> (usize, usize, &str) {
    let mut at = byte.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    let start = text[..at].rfind('\n').map_or(0, |p| p + 1);
    let end = text[at..].find('\n').map_or(text.len(), |p| at + p);
    (text[..at].matches('\n').count() + 1, text[start..at].chars().count() + 1, text[start..end].trim_end())
}

/// The part of a line around a column, and where the column is in it.
fn window(line: &str, column: usize) -> (String, usize) {
    let indent = line.chars().take_while(|c| c.is_whitespace()).count().min(column - 1);
    let from = if column - indent > WIDTH * 2 / 3 { column - WIDTH / 2 } else { indent };
    let rest: Vec<char> = line.chars().skip(from).take(WIDTH + 1).collect();
    let mut s: String = if from > indent { "…".to_string() } else { String::new() };
    // tabs would move the mark below the line
    s.extend(rest.iter().take(WIDTH).map(|c| if c.is_control() || c.is_whitespace() { ' ' } else { *c }));
    if rest.len() > WIDTH {
        s.push('…');
    }
    (s, column - 1 - from + (from > indent) as usize)
}

impl Problem {
    /// Other crates that check a file make their problems with this too, so that all look the same.
    pub fn error(pos: Pos, message: impl Into<String>) -> Problem {
        Problem { warning: false, pos, message: message.into(), help: vec![], calls: vec![] }
    }
    /// Adds a line that says how to repair it.
    pub fn help(mut self, help: impl Into<String>) -> Problem {
        self.help.push(help.into());
        self
    }
    /// Several lines: the place and the message, the line of the source, help, and the calls that led there.
    /// `file` is the name to show, and `text` what was read.
    pub fn show(&self, file: &str, text: &str) -> String {
        let mut s = String::from(file);
        let at = self.pos.byte().map(|b| place(text, b));
        if let Some((line, column, _)) = at {
            let _ = write!(s, ":{line}:{column}");
        }
        let _ = writeln!(s, ": {}{}", if self.warning { "warning: " } else { "" }, self.message);
        if let Some((_, column, line)) = at {
            let (line, mark) = window(line, column);
            let _ = writeln!(s, "  | {line}\n  | {}^", " ".repeat(mark));
        }
        self.help.iter().for_each(|h| s += &format!("  help: {h}\n"));
        for (function, pos) in &self.calls {
            let _ = write!(s, "  in {function}");
            if let Some((n, line)) = pos.line(text) {
                let _ = write!(s, ", called in line {n}: {line}");
            }
            s.push('\n');
        }
        s
    }
}

/// `{tok, hidden}`
pub(crate) fn shape(axes: &[String]) -> String {
    format!("{{{}}}", some(axes.iter().map(|a| a.as_str())))
}

/// A list for a message, not longer than is useful.
pub(crate) fn some<'a>(all: impl Iterator<Item = &'a str>) -> String {
    let all: Vec<&str> = all.collect();
    let s = all[..all.len().min(16)].join(", ");
    if all.len() > 16 { s + ", …" } else { s }
}

/// The name that was probably meant: one that differs in at most two places.
pub fn near<'a>(word: &str, all: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let n = word.chars().count();
    all.filter_map(|x| distance(word, x).map(|d| (d, x))).filter(|(d, _)| *d <= 2 && *d < n).min().map(|x| x.1)
}

fn distance(a: &str, b: &str) -> Option<usize> {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len().abs_diff(b.len()) > 2 {
        return None;
    }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = i;
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (diagonal + (x != y) as usize).min(above + 1).min(row[j] + 1);
            diagonal = above;
        }
    }
    row.pop()
}
