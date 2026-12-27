use super::{after, Fail, list, list0, name, not, num, refuse, Res, text, Why};
use crate::dtype::{DTypes, Elem};
use crate::error::ParseReason;
use crate::rule::Rule;
use crate::sections::{Group, Head, Span};
use crate::types::{Axis, BinaryName, Coord, Digit, InstrId, InstrRef, Layer, Mark, MarkKind, Name, Operand, OperandAxis, Part, Placement, Size, Type, ValueName};
use winnow::seq;
use winnow::combinator::{alt, cut_err, delimited, eof, opt, peek, preceded, repeat, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::token::take_while;

pub(super) fn axis_name(i: &mut &str) -> Res<Name> {
    name("axis name").parse_next(i)
}

/// Padded cells are 0, and no text says so. A number after `start`, as `{0}` in a type or `value=0` after `pad`, is an error of its own.
pub(super) fn no_value<'a>(start: &'static str, end: &'static str) -> impl Parser<&'a str, (), ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let at = i.trim_start();
        match opt(delimited(start, num::<u64>, end)).parse_next(&mut &**i)? {
            None => Ok(()),
            Some(0) => not(at, Rule::F1, format!("padded cells are always 0, so leave out `{}0{end}`", start.trim_start())),
            Some(n) => not(at, Rule::PD3, format!("padded cells are always 0, not {n}")),
        }
    }
}

/// The `k` of `▹×k`: an axis is padded to a multiple of it.
pub(super) fn positive(i: &mut &str) -> Res<usize> {
    let at = *i;
    match num(i)? {
        0 => not(at, Rule::F1, "a multiple of 0 does not exist; expected a number from 1".to_string()),
        n => Ok(n),
    }
}

pub(super) fn layer(i: &mut &str) -> Res<Option<Layer>> {
    let one = |i: &mut &str| {
        let word = &i[..i.find(|c| !Name::allows(c)).unwrap_or(i.len())];
        match !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()) {
            true => num.map(Layer::Number).parse_next(i),
            false => name("a number or the name of a loop").map(Layer::Loop).parse_next(i),
        }
    };
    after("@", one).parse_next(i)
}

pub(super) fn instr_id(i: &mut &str) -> Res<InstrId> {
    seq!(InstrId { name: name("instruction name"), layer: layer }).parse_next(i)
}

pub(crate) fn binary_name(i: &mut &str) -> Res<BinaryName> {
    take_while(1.., |c| Name::allows(c) || c == '.').verify_map(BinaryName::new).context(Why::Item("a binary name")).parse_next(i)
}

pub(super) fn instr_ref(i: &mut &str) -> Res<InstrRef> {
    let mut section = opt(terminated(take_while(1.., Name::allows).verify_map(Name::new), "/"));
    seq!(InstrRef { section: section, binary: binary_name, _: text(":"), id: instr_id }).parse_next(i)
}

pub(crate) fn value_name(i: &mut &str) -> Res<ValueName> {
    let suffix = repeat(0.., preceded(".", cut_err(name("value name suffix"))));
    (name("value name"), layer, suffix).map(|(base, layer, suffix)| ValueName { base, layer, suffix }).parse_next(i)
}

pub(crate) fn digit(i: &mut &str) -> Res<Digit> {
    let level = name("level name").parse_next(i)?;
    if let Some(old) = counted(i) {
        let what = format!("`{level}{old}` is not a name for a digit of `{level}`");
        let help = format!("write `{level}.a` for the outermost digit of the split line and `{level}.b` for the next one, as in `split {level} = {level}.a:4 × {level}.b:2`");
        return refuse(i, Rule::F1, ParseReason::Instead { what, help });
    }
    Ok(Digit { level, part: after(".", part).parse_next(i)? })
}

/// `⟨4⟩`, which was the name of a digit until digits had letters.
pub(crate) fn counted(i: &str) -> Option<&str> {
    let old = &i[..i.find('⟩')? + '⟩'.len_utf8()];
    let count = old.strip_prefix('⟨')?.strip_suffix('⟩')?;
    count.bytes().all(|b| b.is_ascii_digit()).then_some(old)
}

fn part(i: &mut &str) -> Res<Part> {
    let letter = |s: &str| match s.as_bytes() {
        [b @ b'a'..=b'z'] => Part::new((b - b'a').into()),
        _ => None,
    };
    take_while(1.., Name::allows).verify_map(letter).context(Why::Item("one letter from a to z, which names a digit of the level")).parse_next(i)
}

pub(super) fn coord(i: &mut &str) -> Res<Coord> {
    seq!(Coord { digit: digit, _: text(":"), index: num }).parse_next(i)
}

pub(super) fn split(i: &mut &str) -> Res<Vec<Digit>> {
    let at = *i;
    if let Some(digits) = after("/(", terminated(list("·", digit), text(")"))).parse_next(i)? {
        return match &digits[..] {
            [d] => not(at, Rule::F1, format!("a single digit is written without parentheses: `/({d})`")),
            _ => Ok(digits),
        };
    }
    Ok(after("/", digit).parse_next(i)?.into_iter().collect())
}

pub(super) fn axis(i: &mut &str) -> Res<Axis> {
    let bounded = preceded("..", (num, after("▹×", terminated(positive, no_value("{", "}"))))).map(|(max, padded)| match padded {
        None => Size::UpTo(max),
        Some(parts) => Size::PaddedUpTo { max, parts },
    });
    let known = (num, after("▹", terminated(num, no_value("{", "}")))).map(|(actual, padded)| match padded {
        None => Size::Exact(actual),
        Some(to) => Size::Padded { actual, to },
    });
    let size = after(":", alt((bounded, known))).map(|s| s.unwrap_or(Size::Unknown));
    (axis_name, size, split).map(|(name, size, split)| Axis { name, size, split }).parse_next(i)
}

/// `bf16` or `nvfp4(hidden)`, with the space before it.
pub(super) fn elem(known: &DTypes, i: &mut &str) -> Res<Elem> {
    let at = *i;
    let Ok(word) = preceded(" ", take_while(1.., Name::allows)).parse_next(i).map_err(|_: ErrMode<Fail>| ()) else {
        let (what, help) = ("the element type after the axes is missing", "write it there, as in `{tok:8} f32`");
        return refuse(at, Rule::DT1, ParseReason::Instead { what: what.to_string(), help: help.to_string() });
    };
    let Some(dtype) = known.find(word) else { return refuse(&at[1..], Rule::DT1, known.unknown(word)) };
    Ok(Elem { dtype, along: after("(", terminated(axis_name, text(")"))).parse_next(i)? })
}

pub(super) fn ty<'a>(known: &DTypes) -> impl Parser<&'a str, Type, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let (_, axes) = (text("{"), list0("}", axis)).parse_next(i)?;
        let elem = elem(known, i)?;
        let (placement, owner) = tail(i)?;
        let memory = after(" in ", name("name of a memory")).parse_next(i)?;
        Ok(Type { axes, elem, placement, owner, memory })
    }
}

pub(super) fn tail(i: &mut &str) -> Res<(Placement, Vec<Coord>)> {
    // a single ` ^` or a list of marks; two spaces precede after, and `, ` another result, so they cannot be confused
    let alone = terminated(" ^", peek(alt((eof, " ", ","))));
    let full = preceded(alone, repeat(0.., preceded(" +", cut_err(digit)))).map(Placement::Full);
    let kind = alt((" ^".value(MarkKind::Replicated), " +".value(MarkKind::Partial)));
    let marks = repeat(0.., (kind, cut_err(digit)).map(|(kind, digit)| Mark { kind, digit })).map(Placement::Marks);
    let owner = repeat(0.., preceded(" @", cut_err(coord)));
    (alt((full, marks)), owner).parse_next(i)
}

pub(super) fn operand(i: &mut &str) -> Res<Operand> {
    let axis = |i: &mut _| seq!(OperandAxis { name: axis_name, split: split }).parse_next(i);
    seq!(Operand { value: value_name, _: text("["), axes: list0("]", axis) }).parse_next(i)
}

/// `prep on cpu[0]`: what follows `program`.
pub(crate) fn head(i: &mut &str) -> Res<Head> {
    let span = |i: &mut _| (num, after("..", num)).map(|(lo, hi)| hi.map_or(Span::One(lo), |hi| Span::Range(lo, hi))).parse_next(i);
    let mut index = delimited(text("["), list(", ", span), text("]"));
    let mut on = seq!(Group { kind: name("a kind of device"), index: index });
    seq!(Head { name: name("the name of the program"), _: text(" on "), on: on }).parse_next(i)
}
