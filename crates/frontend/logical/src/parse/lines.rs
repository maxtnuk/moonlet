//! Cutting a text into lines: comments, and brackets that go on over several lines.

use crate::problem::{Problem, MAX_PROBLEMS};
use crate::reading::blank;
use crate::syntax::{Comments, Pos};

/// The deepest nesting of brackets.
const MAX_BRACKETS: usize = 32;
/// The most operators in one line. With the limit above, this keeps trees shallow enough to walk by recursion.
const MAX_OPERATORS: usize = 96;

/// One line, or several that belong together because a bracket is open.
pub(super) struct Line {
    pub(super) start: usize,
    /// Without a comment at the end.
    pub(super) end: usize,
    pub(super) indented: bool,
    pub(super) comments: Comments,
}

/// Text that is kept as it is: without the comments and line ends that can be inside of brackets.
pub(super) fn one_line(text: &str) -> String {
    let words: Vec<&str> = text.lines().flat_map(|l| l.split('#').next().unwrap_or(l).split_whitespace()).collect();
    words.join(" ")
}

/// Finds the lines. Those with wrong brackets are reported and left out.
pub(super) fn lines(text: &str, problems: &mut Vec<Problem>) -> (Vec<Line>, Vec<String>) {
    let (mut all, mut above): (Vec<Line>, Vec<String>) = (vec![], vec![]);
    let mut open: Vec<(usize, char)> = vec![];
    let (mut line, mut operators, mut broken): (Option<Line>, usize, bool) = (None, 0, false);
    let mut from = 0;
    for part in text.split_inclusive('\n') {
        let first = part.trim_start().chars().next();
        let flush = first.is_some_and(|c| !matches!(c, ')' | ']' | '}' | '#')) && !part.starts_with(char::is_whitespace);
        if let (Some((at, c)), true) = (open.first(), flush) {
            // a line that begins at the margin is not a continuation
            problems.push(Problem::error(Pos::at(*at), format!("this '{c}' is never closed")));
            (line, operators, broken) = (None, 0, false);
            open.clear();
        }
        let mut comment = None;
        for (at, c) in part.char_indices().map(|(p, c)| (p + from, c)) {
            if c == '#' {
                comment = Some(at);
                break;
            }
            if blank(c) {
                continue;
            }
            let l = line.get_or_insert_with(|| Line { start: at, end: at, indented: part.starts_with(char::is_whitespace), comments: Comments { above: std::mem::take(&mut above), after: None } });
            l.end = at + c.len_utf8();
            match c {
                '(' | '[' | '{' => {
                    open.push((at, c));
                    if open.len() == MAX_BRACKETS + 1 && !broken {
                        broken = true;
                        problems.push(Problem::error(Pos::at(at), format!("brackets are nested more than {MAX_BRACKETS} deep")).help("give a part of the line a name on a line of its own"));
                    }
                }
                ')' | ']' | '}' => {
                    let want = open.pop().map(|(_, o)| match o { '(' => ')', '[' => ']', _ => '}' });
                    if want != Some(c) && !broken {
                        broken = true;
                        problems.push(Problem::error(Pos::at(at), match want {
                            Some(w) => format!("expected '{w}', found '{c}'"),
                            None => format!("this '{c}' closes nothing"),
                        }));
                    }
                }
                _ => {}
            }
            if matches!(c, '+' | '*' | '·' | '⊙' | '⟨' | '[') {
                operators += 1;
                if operators == MAX_OPERATORS + 1 && !broken {
                    broken = true;
                    problems.push(Problem::error(Pos::at(at), format!("a line can have at most {MAX_OPERATORS} operators and selections")).help("give a part of it a name on a line of its own"));
                }
            }
        }
        if let Some(at) = comment {
            let c = text[at + 1..from + part.len()].trim_end().to_string();
            match &mut line {
                Some(l) if open.is_empty() => l.comments.after = Some(c),
                Some(l) => l.comments.above.push(c),
                None => above.push(c),
            }
        }
        if open.is_empty() {
            let done = line.take();
            if !broken {
                all.extend(done);
            }
            (operators, broken) = (0, false);
        }
        from += part.len();
        if problems.len() >= MAX_PROBLEMS {
            return (vec![], vec![]);
        }
    }
    if let Some((at, c)) = open.first() {
        problems.push(Problem::error(Pos::at(*at), format!("this '{c}' is never closed")));
    }
    (all, above)
}
