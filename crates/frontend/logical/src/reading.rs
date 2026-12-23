//! What the parsers of logical programs and of placements share: how a line is read, and how a mistake in it is reported.
//! It is public for `moonlet-compile` only, and can change at any time.

use crate::{Pos, Problem};
use moonlet::Name;
use winnow::combinator::{alt, cut_err, eof, opt, terminated};
use winnow::error::{AddContext, ErrMode, ParserError};
use winnow::prelude::*;
use winnow::stream::{Location, LocatingSlice, Stream};
use winnow::token::{literal, take_while};

// ---------------- errors ----------------

/// Trying an alternative makes an error and throws it away, so it holds no formatted text.
#[derive(Debug)]
pub struct Fail {
    pub at: usize,
    pub why: Why,
}

#[derive(Debug, Clone)]
pub enum Why {
    /// Named by a parser around the one that failed.
    Unnamed,
    Want(&'static str),
    /// Well formed, but not allowed; with help.
    Not(String, &'static str),
}

pub type In<'a> = LocatingSlice<&'a str>;
pub type Res<T> = ModalResult<T, Fail>;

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

pub fn not<T>(at: usize, reason: impl Into<String>, help: &'static str) -> Res<T> {
    Err(ErrMode::Cut(Fail { at, why: Why::Not(reason.into(), help) }))
}

// ---------------- words ----------------

pub fn blank(c: char) -> bool {
    c.is_whitespace() || c == '\u{feff}'
}

/// Blanks and comments. The lines of a placement come without their comments, so there it finds only blanks.
pub fn space(i: &mut In) -> Res<()> {
    loop {
        let n = take_while(0.., blank).parse_next(i)?.len();
        if n == 0 && opt(('#', take_while(0.., |c| c != '\n'))).parse_next(i)?.is_none() {
            return Ok(());
        }
    }
}

/// A symbol, and the space after it.
pub fn t<'a>(s: &'static str) -> impl Parser<In<'a>, (), ErrMode<Fail>> {
    (literal(s), space).void()
}

/// A symbol that has to come here.
pub fn need<'a>(s: &'static str) -> impl Parser<In<'a>, (), ErrMode<Fail>> {
    cut_err(t(s)).context(Why::Want(s))
}

pub fn yes(i: &mut In, s: &'static str) -> Res<bool> {
    Ok(opt(t(s)).parse_next(i)?.is_some())
}

/// `->` or `→`, which mean the same.
pub fn arrow(i: &mut In) -> Res<()> {
    alt((t("->"), t("→"))).parse_next(i)
}

/// Letters, digits and `_`: a name, a reserved word or a number.
pub fn letters<'a>(i: &mut In<'a>) -> Res<&'a str> {
    terminated(take_while(1.., Name::allows), space).parse_next(i)
}

/// Items with `by` between them, at least one.
pub fn separated<'a, T>(i: &mut In<'a>, by: &'static str, item: impl FnMut(&mut In<'a>) -> Res<T>) -> Res<Vec<T>> {
    separated_by(i, t(by), item)
}

/// The same, for a sign that can be written in several ways.
pub fn separated_by<'a, T>(i: &mut In<'a>, mut by: impl Parser<In<'a>, (), ErrMode<Fail>>, mut item: impl FnMut(&mut In<'a>) -> Res<T>) -> Res<Vec<T>> {
    let mut all = vec![item(i)?];
    while opt(by.by_ref()).parse_next(i)?.is_some() {
        all.push(item(i)?);
    }
    Ok(all)
}

/// The beginning of a text, for a message.
pub fn short(text: &str) -> String {
    let s: String = text.chars().take_while(|c| *c != '\n').take(24).collect();
    if s.len() < text.len() { s + "…" } else { s }
}

// ---------------- lines ----------------

/// Reads all of `text[start..end]` with `item`. If a mistake has no help of its own, `guess` gives it from the text where
/// reading stopped.
pub fn read<'a, T>(text: &'a str, start: usize, end: usize, mut item: impl FnMut(&mut In<'a>) -> Res<T>, guess: impl Fn(&str) -> &'static str) -> Result<T, Problem> {
    let mut i = LocatingSlice::new(&text[..end]);
    i.next_slice(start);
    let done = item(&mut i).and_then(|x| cut_err(eof).context(Why::Want("the end of the line")).parse_next(&mut i).map(|_| x));
    done.map_err(|e| {
        let Ok(Fail { at, why }) = e.into_inner() else { unreachable!("input is never incomplete") };
        let rest = &text[at..end];
        let found = if rest.is_empty() { "the end of the line".to_string() } else { format!("'{}'", short(rest)) };
        let (message, help) = match why {
            Why::Unnamed => (format!("unexpected {found}"), ""),
            // what has to be written like this is quoted, and a description is not
            Why::Want(w) => (format!("expected {}, found {found}", if w.len() <= 2 || matches!(w, "over" | "fill") { format!("'{w}'") } else { w.to_string() }), ""),
            Why::Not(reason, help) => (reason, help),
        };
        let help = if help.is_empty() { guess(rest) } else { help };
        let p = Problem::error(Pos::at(at), message);
        if help.is_empty() { p } else { p.help(help) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test]
    fn a_byte_order_mark_is_a_blank() {
        let mut i = LocatingSlice::new(" \t\u{feff}x");
        space(&mut i).unwrap();
        assert_eq!(i.next_slice(i.eof_offset()), "x");
    }

    #[test_case("-> x", Some("x"); "typed")]
    #[test_case("→x", Some("x"); "as it is printed")]
    #[test_case("- > x", None; "two signs")]
    fn arrows(text: &str, rest: Option<&str>) {
        let mut i = LocatingSlice::new(text);
        assert_eq!(arrow(&mut i).ok().map(|()| i.next_slice(i.eof_offset())), rest);
    }

    fn message(text: &str, why: Why) -> String {
        read(text, 0, text.len(), |_| -> Res<()> { Err(ErrMode::Cut(Fail { at: 0, why: why.clone() })) }, |_| "").unwrap_err().message
    }

    #[test_case("fil", "x" => "expected fil, found 'x'"; "three are a description")]
    #[test_case("over", "x" => "expected 'over', found 'x'"; "over is a word of the grammar")]
    #[test_case("fill", "" => "expected 'fill', found the end of the line"; "fill is one too")]
    fn what_was_expected(want: &'static str, text: &str) -> String {
        message(text, Why::Want(want))
    }
}
