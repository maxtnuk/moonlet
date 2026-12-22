//! Reading a placement. Spacing is free, and each line is read by itself, so that one mistake does not hide the next.

use crate::placement::*;
use moonlet::Name;
use moonlet_logical::syntax::Comments;
use moonlet_logical::{Ident, Pos, Problem, MAX_PROBLEMS};
use winnow::combinator::{alt, cut_err, eof, opt, peek, terminated};
use winnow::error::{AddContext, ErrMode, ParserError};
use winnow::prelude::*;
use winnow::stream::{Location, LocatingSlice, Stream};
use winnow::token::{literal, take_while};

const LOGICAL: &str = ".logical.moonlet";
const TOPOLOGY: &str = ".topo.moonlet";

// ---------------- errors ----------------

#[derive(Debug)]
struct Fail {
    at: usize,
    why: Why,
}

#[derive(Debug, Clone)]
enum Why {
    /// Named by a parser around the one that failed.
    Unnamed,
    Want(&'static str),
    /// Well formed, but not allowed; with help.
    Not(String, &'static str),
}

type In<'a> = LocatingSlice<&'a str>;
type Res<T> = ModalResult<T, Fail>;

impl<'a> ParserError<In<'a>> for Fail {
    type Inner = Fail;
    fn from_input(i: &In<'a>) -> Fail {
        Fail { at: i.current_token_start(), why: Why::Unnamed }
    }
    fn into_inner(self) -> Result<Fail, Fail> {
        Ok(self)
    }
}

/// The innermost name stays.
impl<'a> AddContext<In<'a>, Why> for Fail {
    fn add_context(mut self, _: &In<'a>, _: &<In<'a> as Stream>::Checkpoint, why: Why) -> Fail {
        if let Why::Unnamed = self.why {
            self.why = why;
        }
        self
    }
}

fn not<T>(at: usize, reason: impl Into<String>, help: &'static str) -> Res<T> {
    Err(ErrMode::Cut(Fail { at, why: Why::Not(reason.into(), help) }))
}

// ---------------- words ----------------

fn blank(c: char) -> bool {
    c.is_whitespace() || c == '\u{feff}'
}

fn space(i: &mut In) -> Res<()> {
    take_while(0.., blank).void().parse_next(i)
}

/// A symbol, and the space after it.
fn t<'a>(s: &'static str) -> impl Parser<In<'a>, (), ErrMode<Fail>> {
    (literal(s), space).void()
}

/// A symbol that has to come here.
fn need<'a>(s: &'static str) -> impl Parser<In<'a>, (), ErrMode<Fail>> {
    cut_err(t(s)).context(Why::Want(s))
}

fn yes(i: &mut In, s: &'static str) -> Res<bool> {
    Ok(opt(t(s)).parse_next(i)?.is_some())
}

/// Letters, digits and `_`.
fn raw<'a>(i: &mut In<'a>) -> Res<&'a str> {
    terminated(take_while(1.., |c: char| c.is_alphanumeric() || c == '_'), space).parse_next(i)
}

/// The name of something in the logical file.
fn name<'a>(what: &'static str) -> impl Parser<In<'a>, Ident, ErrMode<Fail>> {
    cut_err(|i: &mut In| {
        let at = i.current_token_start();
        let s = raw(i)?;
        match Ident::new(s) {
            Some(mut n) => {
                n.pos = Pos::at(at);
                Ok(n)
            }
            None if s.starts_with(|c: char| c.is_ascii_digit()) => Err(ErrMode::Backtrack(Fail { at, why: Why::Unnamed })),
            None => not(at, "nothing in a logical file can have this name", "it is a word of the grammar, or too long"),
        }
    })
    .context(Why::Want(what))
}

fn level(i: &mut In) -> Res<LevelRef> {
    let at = i.current_token_start();
    let s = cut_err(raw).context(Why::Want("a level of the topology")).parse_next(i)?;
    Ok(LevelRef { name: Name::new(s).expect("both have the same letters"), pos: Pos::at(at) })
}

fn size(i: &mut In) -> Res<usize> {
    let at = i.current_token_start();
    let s = cut_err(raw).context(Why::Want("a number")).parse_next(i)?;
    match s.parse() {
        Ok(0) => not(at, "a size has to be at least 1", ""),
        Ok(n) => Ok(n),
        Err(_) if s.bytes().all(|c| c.is_ascii_digit()) => not(at, "this number is too large", ""),
        Err(_) => Err(ErrMode::Cut(Fail { at, why: Why::Want("a number") })),
    }
}

/// Items with `by` between them, at least one.
fn list<'a, T>(i: &mut In<'a>, by: &'static str, mut item: impl FnMut(&mut In<'a>) -> Res<T>) -> Res<Vec<T>> {
    let mut all = vec![item(i)?];
    while yes(i, by)? {
        all.push(item(i)?);
    }
    Ok(all)
}

// ---------------- lines ----------------

/// `place model on G:`
fn head(i: &mut In) -> Res<(Ident, Ident)> {
    raw(i)?;
    let function = name("the function to place").parse_next(i)?;
    cut_err(raw.verify(|w: &str| w == "on")).context(Why::Want("on")).parse_next(i)?;
    let on = name("a name for the topology").parse_next(i)?;
    need(":").parse_next(i)?;
    Ok((function, on))
}

fn line(i: &mut In) -> Res<LineKind> {
    let order = peek(opt((raw, literal("→")))).parse_next(i)?.is_some();
    if order {
        let axis = name("an axis").parse_next(i)?;
        need("→").parse_next(i)?;
        need("(").parse_next(i)?;
        let levels = list(i, "·", level)?;
        need(")").parse_next(i)?;
        return Ok(LineKind::Order { axis, levels });
    }
    let levels = list(i, ",", level)?;
    need(":").parse_next(i)?;
    Ok(LineKind::Divide { levels, what: what(i)? })
}

fn what(i: &mut In) -> Res<What> {
    if yes(i, "(")? {
        let parts = list(i, "·", |i| Ok(Part { axis: name("an axis").parse_next(i)?, pieces: if yes(i, ":")? { Some(size(i)?) } else { None } }))?;
        need(")").parse_next(i)?;
        return Ok(What::Axes(parts));
    }
    let first = name("an axis").parse_next(i)?;
    if yes(i, "(")? {
        let sizes = list(i, "·", size)?;
        need(")").parse_next(i)?;
        return Ok(What::Blocks(first, sizes));
    }
    if peek(opt(alt((literal("."), literal(","))))).parse_next(i)?.is_none() {
        return Ok(What::Axis(first));
    }
    let mut all = vec![];
    let mut next = Some(first);
    while let Some(first) = next {
        let at = i.current_token_start();
        let mut input = vec![first];
        while yes(i, ".")? {
            input.push(name("an axis").parse_next(i)?);
        }
        let axis = input.pop().expect("it has at least one");
        if input.is_empty() {
            return not(at, format!("only the axes of single inputs, such as x.{axis}, can stand in a list"), "write a line for each axis");
        }
        all.push(InputAxis { input, axis });
        next = if yes(i, ",")? { Some(name("an input and its axis, such as x.hidden").parse_next(i)?) } else { None };
    }
    Ok(What::Inputs(all))
}

/// Reads all of `text[start..end]` with `item`.
fn read<'a, T>(text: &'a str, start: usize, end: usize, mut item: impl FnMut(&mut In<'a>) -> Res<T>) -> Result<T, Problem> {
    let mut i = LocatingSlice::new(&text[..end]);
    i.next_slice(start);
    let done = item(&mut i).and_then(|x| cut_err(eof).context(Why::Want("the end of the line")).parse_next(&mut i).map(|_| x));
    done.map_err(|e| {
        let Ok(Fail { at, why }) = e.into_inner() else { unreachable!("input is never incomplete") };
        let rest = &text[at..end];
        let short: String = rest.chars().take(24).collect();
        let found = if rest.is_empty() { "the end of the line".to_string() } else { format!("'{short}{}'", if short.len() < rest.len() { "…" } else { "" }) };
        let (message, help) = match why {
            Why::Unnamed => (format!("unexpected {found}"), ""),
            Why::Want(w) => (format!("expected {}, found {found}", if w.chars().count() <= 2 { format!("'{w}'") } else { w.to_string() }), ""),
            Why::Not(reason, help) => (reason, help),
        };
        let help = match rest {
            _ if !help.is_empty() => help,
            r if r.starts_with("->") => "the arrow is written →",
            r if r.starts_with('*') || r.starts_with('×') || r.starts_with('⋅') => "the sign between the parts is ·",
            r if r.starts_with(',') => "parts in parentheses have · between them",
            _ => "",
        };
        let p = Problem::error(Pos::at(at), message);
        if help.is_empty() { p } else { p.help(help) }
    })
}

/// The rest of a line that starts with `word`. A level or axis can have this name too: `use: hidden`.
fn after<'a>(body: &'a str, word: &str) -> Option<&'a str> {
    let rest = body.strip_prefix(word)?;
    let next = rest.trim_start_matches(blank);
    let own = next.starts_with([':', ',', '→']) || (next.len() == rest.len() && !rest.is_empty());
    (!own).then_some(next)
}

impl Placement {
    /// Reads a file. All lines with mistakes are reported, at most [`MAX_PROBLEMS`]. Whether the axes and levels exist is
    /// checked by [`crate::bind`].
    pub fn parse(text: &str) -> Result<Placement, Vec<Problem>> {
        let mut problems: Vec<Problem> = vec![];
        let (mut logical, mut topology): (Option<Use>, Option<Use>) = (None, None);
        // the names are missing if the line has a mistake
        let mut head_line: Option<(Comments, Option<(Ident, Ident)>)> = None;
        let (mut lines, mut above) = (vec![], vec![]);
        let mut early = false;
        let mut from = 0;
        for part in text.split_inclusive('\n') {
            let begin = from;
            from += part.len();
            if problems.len() >= MAX_PROBLEMS {
                break;
            }
            let (code, comment) = match part.split_once('#') {
                Some((code, c)) => (code, Some(c.trim_end().to_string())),
                None => (part, None),
            };
            let body = code.trim_matches(blank);
            if body.is_empty() {
                above.extend(comment);
                continue;
            }
            let start = begin + (code.len() - code.trim_start_matches(blank).len());
            let end = start + body.len();
            let pos = Pos::at(start);
            let comments = Comments { above: std::mem::take(&mut above), after: comment };
            if let Some(file) = after(body, "use") {
                let at = Pos::at(end - file.len());
                let (slot, kind) = if file.ends_with(LOGICAL) {
                    (&mut logical, "logical file")
                } else if file.ends_with(TOPOLOGY) {
                    (&mut topology, "topology")
                } else {
                    problems.push(Problem::error(at, format!("use needs a file whose name ends in {LOGICAL} or {TOPOLOGY}")));
                    continue;
                };
                if slot.is_some() {
                    problems.push(Problem::error(at, format!("there are two use lines with a {kind}")));
                } else if head_line.is_some() || !lines.is_empty() {
                    problems.push(Problem::error(pos, "the use lines come before all others"));
                }
                *slot = Some(Use { comments, pos, file: file.to_string() });
            } else if after(body, "place").is_some() {
                if head_line.is_some() {
                    problems.push(Problem::error(pos, "there are two place lines").help("write a file for each placement"));
                    continue;
                }
                let r = read(text, start, end, head).map_err(|p| problems.push(p)).ok();
                head_line = Some((comments, r));
            } else {
                if head_line.is_none() && !early {
                    early = true;
                    problems.push(Problem::error(pos, "before this there has to be a line 'place <function> on <topology>:'"));
                }
                match read(text, start, end, line) {
                    Ok(kind) => lines.push(Line { comments, kind }),
                    Err(p) => problems.push(p),
                }
            }
        }
        if head_line.is_none() && !early && problems.len() < MAX_PROBLEMS {
            problems.push(Problem::error(Pos::NONE, "there is no line 'place <function> on <topology>:'"));
        }
        let (missing, given) = if logical.is_none() { (LOGICAL, &topology) } else { (TOPOLOGY, &logical) };
        if let (Some(u), true) = (given, logical.is_none() || topology.is_none()) {
            problems.push(Problem::error(u.pos, format!("there is no line 'use <name>{missing}'")).help("write both use lines, or none"));
        }
        match (head_line, problems.is_empty()) {
            (Some((comments, Some((function, on)))), true) => {
                let uses = logical.zip(topology).map(|(logical, topology)| Uses { logical, topology });
                Ok(Placement { uses, comments, function, on, lines, end: above })
            }
            _ => {
                problems.sort_by_key(|p| p.pos.byte());
                Err(problems)
            }
        }
    }
}

impl std::str::FromStr for Placement {
    type Err = Vec<Problem>;
    fn from_str(text: &str) -> Result<Placement, Vec<Problem>> {
        Placement::parse(text)
    }
}
