use crate::syntax::Pos;
use crate::Help;
use moonlet::shapes::{draw, Row};
use moonlet::{codes, Name};
use std::fmt::Write;

/// Reading and checking stop after this many.
pub const MAX_PROBLEMS: usize = 100;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub warning: bool,
    pub pos: Pos,
    pub message: String,
    /// The shapes that the message compares.
    pub shapes: Vec<Row>,
    pub help: Vec<Help>,
    /// The calls that led here, innermost first: the function called, and where.
    pub calls: Vec<(String, Pos)>,
}

/// For programs that show problems in their own way. All numbers count characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    /// From 1.
    pub line: usize,
    /// From 1.
    pub column: usize,
    /// How long the name or number is that begins there. It is 1 for a sign, and 0 at the end of a line.
    pub length: usize,
}

impl Pos {
    /// `None` for [`Pos::NONE`].
    pub fn place(self, text: &str) -> Option<Place> {
        let (line, column, all) = place(text, self.byte()?);
        let rest = || all.chars().skip(column - 1);
        let length = rest().take_while(|c| Name::allows(*c)).count().max(rest().take(1).count());
        Some(Place { line, column, length })
    }
    /// `None` for [`Pos::NONE`].
    pub fn line(self, text: &str) -> Option<(usize, String)> {
        let (n, column, line) = place(text, self.byte()?);
        Some((n, window(line, column).0))
    }
}

const WIDTH: usize = 120;

/// Line and column from 1, in characters, and the text of the line.
fn place(text: &str, byte: usize) -> (usize, usize, &str) {
    let mut at = byte.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    let start = text[..at].rfind('\n').map_or(0, |p| p + 1);
    let end = text[at..].find('\n').map_or(text.len(), |p| at + p);
    (text[..at].matches('\n').count() + 1, text[start..at].chars().count() + 1, text[start..end].trim_end())
}

fn window(line: &str, column: usize) -> (String, usize) {
    let indent = line.chars().take_while(|c| c.is_whitespace()).count().min(column - 1);
    let from = if column - indent > WIDTH * 2 / 3 { column - WIDTH / 2 } else { indent };
    let rest: Vec<char> = line.chars().skip(from).take(WIDTH + 1).collect();
    let mut s: String = if from > indent { "…".to_string() } else { String::new() };
    // a tab would put the mark `^`, which is on the next line, into another column
    s.extend(rest.iter().take(WIDTH).map(|c| if c.is_control() || c.is_whitespace() { ' ' } else { *c }));
    if rest.len() > WIDTH {
        s.push('…');
    }
    (s, column - 1 - from + (from > indent) as usize)
}

impl Problem {
    /// Other crates that check a file make their problems with this too, so that all look the same.
    pub fn error(pos: Pos, message: impl Into<String>) -> Problem {
        Problem { warning: false, pos, message: message.into(), shapes: vec![], help: vec![], calls: vec![] }
    }
    /// A message with the shapes that it compares, as the functions of [`moonlet::shapes`] give them.
    pub fn shapes(pos: Pos, (message, shapes): (String, Vec<Row>)) -> Problem {
        Problem { shapes, ..Problem::error(pos, message) }
    }
    pub fn help(mut self, help: impl Into<Help>) -> Problem {
        self.help.push(help.into());
        self
    }
    /// `file` is only a name to show, and `text` is what was read.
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
        s += &draw(&self.shapes);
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
    format!("{{{}}}", first(axes.iter().map(|a| a.as_str()), |a| a.join(", ")))
}

/// Enough for all operations that a model can call.
const SHOWN: usize = 20;

/// `` `gate`, `up` ``
pub(crate) fn some<'a>(all: impl Iterator<Item = &'a str>) -> String {
    first(all, |a| codes(a))
}

fn first<'a>(all: impl Iterator<Item = &'a str>, write: impl Fn(&[&str]) -> String) -> String {
    let all: Vec<&str> = all.collect();
    let s = write(&all[..all.len().min(SHOWN)]);
    if all.len() > SHOWN { s + ", …" } else { s }
}
