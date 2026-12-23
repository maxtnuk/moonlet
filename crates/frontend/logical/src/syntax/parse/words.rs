//! Names, numbers and lists.

use crate::reading::{arrow, letters, need, not, short, space, t, yes, Fail, In, Res, Why};
use crate::syntax::{Ident, Layers, MAX_NAME, RESERVED};
use moonlet::error::DecimalError;
use moonlet::Decimal;
use winnow::combinator::{alt, cut_err, not as not_next, opt, peek, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::stream::{Location, LocatingSlice};
use winnow::token::{literal, one_of, take_while};

/// A name or a reserved word.
pub(super) fn raw<'a>(i: &mut In<'a>) -> Res<&'a str> {
    letters.verify(|s: &str| !s.starts_with(|c: char| c.is_ascii_digit())).parse_next(i)
}

pub(super) fn word<'a>(w: &'static str) -> impl Parser<In<'a>, (), ErrMode<Fail>> {
    raw.verify(move |s: &str| s == w).void()
}

/// The help for a name that begins with a digit.
pub(super) const NAMES: &str = "a name begins with a letter or _";

/// What comes next, if it begins with a digit but is not a number: `2nd`.
pub(super) fn digit_first<'a>(i: &mut In<'a>) -> Res<Option<&'a str>> {
    let s = peek(opt(letters)).parse_next(i)?;
    Ok(s.filter(|s| s.starts_with(|c: char| c.is_ascii_digit()) && s.parse::<f64>().is_err()))
}

pub(super) fn ident(i: &mut In) -> Res<Ident> {
    let at = i.current_token_start();
    if let Some(s) = digit_first(i)? {
        return Err(ErrMode::Backtrack(Fail { at, why: Why::Not(format!("'{}' cannot be a name, because it begins with a digit", short(s)), NAMES) }));
    }
    let s = raw.parse_next(i)?;
    if s.chars().count() > MAX_NAME {
        return not(at, format!("this name is longer than {MAX_NAME} characters"), "");
    }
    if RESERVED.contains(&s) {
        return Err(ErrMode::Backtrack(Fail { at, why: Why::Not(format!("'{s}' cannot be a name, because it is a word of the grammar"), "choose another name") }));
    }
    Ok(Ident::read(s, at))
}

pub(super) fn name<'a>(what: &'static str) -> impl Parser<In<'a>, Ident, ErrMode<Fail>> {
    cut_err(ident).context(Why::Want(what))
}

pub(super) fn number(i: &mut In) -> Res<usize> {
    let at = i.current_token_start();
    let s: &str = terminated(take_while(1.., |c: char| c.is_ascii_digit()), space).parse_next(i)?;
    s.parse().or_else(|_| not(at, "this number is too large", ""))
}

/// `3`, or `-1` for the last entry.
pub(super) fn entry(i: &mut In) -> Res<i64> {
    let at = i.current_token_start();
    let digits = take_while(1.., |c: char| c.is_ascii_digit());
    let s: &str = terminated((opt(literal("-")), digits).take(), space).parse_next(i)?;
    s.parse().or_else(|_| not(at, "this number is too large", ""))
}

/// `0.5`, `-2` or `-inf` in a formula. In contrast to [`decimal`], a sign ends it: `1-x`.
pub(super) fn constant(i: &mut In) -> Res<Option<Decimal>> {
    let at = i.current_token_start();
    let digits = || take_while(1.., |c: char| c.is_ascii_digit());
    let exponent = (one_of(['e', 'E']), opt(one_of(['+', '-'])), digits());
    // `inf` without a sign is read as a name, because a value can be called so
    let number = alt((literal("-inf").void(), (opt(literal("-")), digits(), opt((literal("."), digits())), opt(exponent)).void()));
    let number = (number, not_next(one_of(|c: char| c.is_alphanumeric() || c == '_' || c == '.'))).take();
    let Some(s) = opt(terminated(number, space)).parse_next(i)? else { return Ok(None) };
    let s: &str = s;
    s.parse().map(Some).or_else(|e: DecimalError| not(at, e.to_string(), ""))
}

/// The value of an attribute. What begins like a number has to be one.
pub(super) fn decimal(key: &str, i: &mut In) -> Res<Decimal> {
    let at = i.current_token_start();
    let first = |c: char| c.is_ascii_digit() || matches!(c, '.' | '+' | '-');
    let s: &str = terminated(take_while(1.., |c: char| c.is_ascii_alphanumeric() || first(c)), space).verify(|s: &str| s.starts_with(first)).parse_next(i)?;
    Decimal::read(key, s).or_else(|e: DecimalError| match digit_first(&mut LocatingSlice::new(s)) {
        Ok(Some(word)) if word.len() == s.len() => not(at, format!("'{}' is not a number, and it cannot be a name, because it begins with a digit", short(s)), NAMES),
        _ => not(at, e.to_string(), "a number is written like 1e-5 or 0.5"),
    })
}

pub(super) fn size(i: &mut In) -> Res<usize> {
    let at = i.current_token_start();
    match cut_err(number).context(Why::Want("a size (a number)")).parse_next(i)? {
        0 => not(at, "a size has to be at least 1", ""),
        n => Ok(n),
    }
}

pub(super) fn need_arrow(i: &mut In) -> Res<()> {
    cut_err(arrow).context(Why::Want("->")).parse_next(i)
}

/// Items with commas between them, up to `close`. A comma after the last one is allowed.
pub(super) fn list<'a, T>(i: &mut In<'a>, close: &'static str, mut item: impl FnMut(&mut In<'a>) -> Res<T>) -> Res<Vec<T>> {
    let mut all = vec![];
    while !yes(i, close)? {
        all.push(item(i)?);
        if !yes(i, ",")? {
            need(close).context(Why::Want(close)).parse_next(i)?;
            break;
        }
    }
    Ok(all)
}

/// The axes of `*[a, b]`, after the bracket.
pub(super) fn axes(i: &mut In) -> Res<Vec<Ident>> {
    let at = i.current_token_start();
    let all = list(i, "]", |i| name("an axis").parse_next(i))?;
    if all.is_empty() { not(at, "*[ ] needs the axes to sum over", "for a product of matching entries write *") } else { Ok(all) }
}

pub(super) fn layers(i: &mut In) -> Res<Layers> {
    let axis = name("an axis").parse_next(i)?;
    let range = opt((t("["), cut_err(number).context(Why::Want("the first number")), need(".."), cut_err(number).context(Why::Want("the last number")), need("]"))).parse_next(i)?;
    Ok(Layers { axis, range: range.map(|r| (r.1, r.3)) })
}
