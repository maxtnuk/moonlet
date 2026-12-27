use super::{after, Fail, field, list, name, not, num, refuse, Res, text, under, Why};
use super::types::{axis_name, binary_name, coord, digit, instr_id, instr_ref, no_value, operand, positive, ty, value_name};
use crate::ir::decimal::Decimal;
use crate::dtype::DTypes;
use crate::error::OpError;
use crate::ops::{Attr, AttrDef, AttrKind, Def, Instructions, Kind, Op, OpDef, FROM_OUTSIDE};
use crate::ir::order::{Addend, ReduceOrder};
use crate::rule::Rule;
use crate::system::Placed;
use crate::types::{Bound, Carry, Cond, FileAxis, Hop, Instr, Layer, Name, Operand, Part, Range, ReduceGroup, ReduceOp, Rounds, Value};
use std::sync::Arc;
use winnow::seq;
use winnow::combinator::{alt, cut_err, delimited, opt, preceded, repeat, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::token::take_while;

/// Other forms than the one that is printed can be read too.
fn decimal(key: &str, i: &mut &str) -> Res<Decimal> {
    let at = *i;
    let s: &str = take_while(1.., |c: char| !c.is_whitespace()).context(Why::Item("a number such as 1e-5")).parse_next(i)?;
    Decimal::read(key, s).or_else(|e| refuse(at, Rule::F1, e))
}

fn reduce_op(i: &mut &str) -> Res<ReduceOp> {
    let at = *i;
    match name("op").parse_next(i)?.as_str() {
        "sum" => Ok(ReduceOp::Sum),
        x => not(at, Rule::AR3, format!("unknown `op={x}`")),
    }
}

/// `chip:ld1: load …`. `file` are the definitions of the file.
pub(crate) fn placed<'a>(known: &Instructions, file: &[Arc<OpDef>]) -> impl Parser<&'a str, Placed, ErrMode<Fail>> {
    move |i: &mut &'a str| seq!(Placed { binary: binary_name, _: text(":"), instr: instr(known, file) }).parse_next(i)
}

pub(super) fn instr<'a>(known: &Instructions, file: &[Arc<OpDef>]) -> impl Parser<&'a str, Instr, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let (id, _) = (instr_id, text(": ")).parse_next(i)?;
        let op = op(known, file).parse_next(i)?;
        " → ".context(Why::Arrow(op.mnemonic())).parse_next(i)?;
        let value = |i: &mut &'a str| value(known.dtypes(), i);
        let out = value(i)?;
        let mut more = (1..op.results()).map(|_| preceded(text(", "), value).parse_next(i)).collect::<Res<Vec<_>>>()?;
        // what a loop puts together comes after what it carries, and only the body says how much that is
        while matches!(op.kind(), Kind::Loop { .. }) && i.starts_with(", ") {
            more.push(preceded(text(", "), value).parse_next(i)?);
        }
        let after = after("  after(", terminated(list(", ", instr_ref), text(")"))).parse_next(i)?.unwrap_or_default();
        Ok(Instr { id, op, out, more, after, bodies: vec![] })
    }
}

fn value(known: &DTypes, i: &mut &str) -> Res<Value> {
    seq!(Value { name: value_name, _: text(" : "), ty: ty(known) }).parse_next(i)
}

pub(super) fn op<'a>(known: &Instructions, file: &[Arc<OpDef>]) -> impl Parser<&'a str, Op, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let at = *i;
        let word = name("instruction").parse_next(i)?;
        let rest = *i;
        text(" ").parse_next(i)?;
        let of_file = || file.iter().find(|d| d.name() == word.as_str()).map(|d| Def::from(d.clone()));
        match known.find(word.as_str()).or_else(of_file) {
            Some(def) => {
                *i = rest;
                text(def.syntax().gap()).parse_next(i)?;
                fields(def, i)
            }
            None => refuse(at, Rule::F2, OpError::Unknown { name: word.as_str().to_string() }),
        }
    }
}

fn fields(def: Def, i: &mut &str) -> Res<Op> {
    let (at, s) = (*i, def.syntax());
    let mut operands = vec![];
    // only an operand can follow a comma
    while operands.len() < s.operands || s.more && i.starts_with(", ") {
        if !operands.is_empty() {
            text(", ").parse_next(i)?;
        }
        operands.push(if s.bare { value_name.map(|value| Operand { value, axes: vec![] }).parse_next(i)? } else { operand(i)? });
    }
    let mut attrs = vec![];
    for a in &s.attrs {
        if let Some((key, field)) = s.surplus(a, i) {
            return not(i.trim_start(), Rule::F1, format!("`{}` has no `{key}=`; remove `{field}`", s.name));
        }
        attrs.push(under(a.rule, |i: &mut _| attr(a, i)).parse_next(i)?);
    }
    Op::of(def, operands, attrs).or_else(|e| refuse(at, Rule::F1, e))
}

fn attr(a: &AttrDef, i: &mut &str) -> Res<Attr> {
    match a.kind {
        AttrKind::Coords => return after(a.text, list(",", coord)).map(|at| Attr::Coords(at.unwrap_or_default())).parse_next(i),
        AttrKind::File => return terminated(file, text(FROM_OUTSIDE)).map(Attr::File).parse_next(i),
        AttrKind::Hops => return hops(i).map(Attr::Hops),
        AttrKind::Carry => {
            let one = |i: &mut _| seq!(Carry { name: value_name, _: text("="), first: value_name }).parse_next(i);
            return after(a.text, list(", ", one)).map(|all| Attr::Carry(all.unwrap_or_default())).parse_next(i);
        }
        _ if a.key.is_empty() => text(a.text).void().parse_next(i)?,
        AttrKind::Decimal => a.text.context(Why::Decimal(a.text.trim_start())).void().parse_next(i)?,
        AttrKind::ReduceOrder => a.text.context(Why::ReduceOrder(a.text.trim_start())).void().parse_next(i)?,
        _ => field(a.text, winnow::combinator::empty).parse_next(i)?,
    }
    match a.kind {
        AttrKind::Axis => name(a.key).map(Attr::Axis).parse_next(i),
        AttrKind::Axes => list(",", axis_name).map(Attr::Axes).parse_next(i),
        AttrKind::NewAxis => (axis_name, text(":"), num).map(|(name, _, size)| Attr::NewAxis { name, size }).parse_next(i),
        AttrKind::Number => num.map(Attr::Number).parse_next(i),
        AttrKind::Decimal => decimal(a.key, i).map(Attr::Decimal),
        AttrKind::Resize => {
            let bounded = preceded("..", (num, text("→×"), positive)).map(|(max, _, parts)| Attr::ResizeUpTo { max, parts });
            let known = (num, text("→"), num).map(|(from, _, to)| Attr::Resize { from, to });
            terminated(alt((bounded, known)), no_value(" value=", "")).parse_next(i)
        }
        AttrKind::Renaming => renaming(i),
        AttrKind::Unflatten => {
            let one = |i: &mut _| (axis_name, text(":"), num).map(|(name, _, size)| (name, size)).parse_next(i);
            (axis_name, text("→"), list(",", one)).map(|(from, _, to)| Attr::Unflatten { from, to }).parse_next(i)
        }
        AttrKind::Flatten => (list(",", axis_name), text("→"), axis_name).map(|(from, _, to)| Attr::Flatten { from, to }).parse_next(i),
        AttrKind::Cut => (axis_name, text("→"), axis_name, text(":"), num).map(|(from, _, to, _, size)| Attr::Cut { from, to, size }).parse_next(i),
        AttrKind::Join => (list(",", axis_name), text("→"), axis_name).map(|(from, _, to)| Attr::Join { from, to }).parse_next(i),
        AttrKind::Level => level_group(a.key, i).map(Attr::Group),
        AttrKind::LevelOrStage => level_or_stage(a.key, i).map(Attr::Group),
        AttrKind::Order => delimited(text("["), list(" ", num), text("]")).map(Attr::Order).parse_next(i),
        AttrKind::ReduceOp => reduce_op(i).map(Attr::ReduceOp),
        AttrKind::ReduceOrder => reduce_order(i).map(Attr::ReduceOrder),
        AttrKind::Program => name("the name of a program").map(Attr::Program).parse_next(i),
        AttrKind::Rounds => {
            let r = rounds(i)?;
            let at = *i;
            match after(" ahead=", num).parse_next(i)? {
                Some(0) => not(at, Rule::F1, "without rounds that begin early, there is no `ahead=`".to_string()),
                ahead => Ok(Attr::Rounds(Rounds { ahead: ahead.unwrap_or(0), ..r })),
            }
        }
        AttrKind::File | AttrKind::Coords | AttrKind::Hops | AttrKind::Carry => unreachable!("read above"),
    }
}

/// `[layer:4=0, h]`, or nothing.
fn file(i: &mut &str) -> Res<Vec<FileAxis>> {
    let at = *i;
    let one = |i: &mut _| {
        let name = axis_name(i)?;
        match after(":", (num, text("="), layer)).parse_next(i)? {
            Some((size, _, at)) => Ok(FileAxis::One { name, size, at }),
            None => Ok(FileAxis::All(name)),
        }
    };
    let axes = after("[", terminated(list(", ", one), text("]"))).parse_next(i)?.unwrap_or_default();
    if !axes.is_empty() && axes.iter().all(|a| matches!(a, FileAxis::All(_))) {
        return not(at, Rule::F1, "a `load` of a whole input is written without brackets; one entry of an axis is read with `[<axis>:<size>=<number>, …]`".to_string());
    }
    Ok(axes)
}

/// The number of an entry, or the loop whose round has that number.
fn layer(i: &mut &str) -> Res<Layer> {
    if i.starts_with(|c: char| c.is_ascii_digit()) { num.map(Layer::Number).parse_next(i) } else { name("the number of an entry, or the name of a loop").map(Layer::Loop).parse_next(i) }
}

/// `any`, `[0 1 2 3]` or `[[0 1] [2 3]]`.
fn reduce_order(i: &mut &str) -> Res<ReduceOrder> {
    /// As many as anybody writes, and few enough for the stack.
    const DEEP: usize = 64;
    fn items(deep: usize, i: &mut &str) -> Res<Vec<Addend>> {
        let at = *i;
        if deep > DEEP {
            return not(at, Rule::F1, format!("an `order` has more than {DEEP} brackets inside one another"));
        }
        let one = |i: &mut &str| if i.starts_with('[') { items(deep + 1, i).map(Addend::Sum) } else { num(i).map(Addend::Place) };
        let all: Vec<Addend> = delimited(text("["), list(" ", one), text("]")).parse_next(i)?;
        let alone = matches!(all[..], [Addend::Sum(_)]) || deep > 1 && all.len() == 1;
        if alone { not(at, Rule::F1, "brackets around a single summand: leave them out".to_string()) } else { Ok(all) }
    }
    if opt("any").parse_next(i)?.is_some() {
        return Ok(ReduceOrder::any());
    }
    let at = *i;
    if !i.starts_with('[') {
        return not(at, Rule::F1, "`order=` must be a list, such as `[0 1 2 3]` or `[[0 1] [2 3]]`, or `any`".to_string());
    }
    let all = items(1, i)?;
    ReduceOrder::of(all).map_or_else(|| not(at, Rule::F1, "an empty list".to_string()), Ok)
}

/// `chip`, `chip.a` or `chip.a·chip.c`.
fn level_group(key: &'static str, i: &mut &str) -> Res<ReduceGroup> {
    let at = *i;
    name(key).parse_next(&mut &**i)?;
    let digits = list("·", digit).parse_next(i)?;
    let level = &digits[0].level;
    let parts: Vec<Part> = digits.iter().filter_map(|d| d.part).collect();
    let fits = digits.iter().all(|d| d.level == *level) && (digits.len() == 1 || parts.len() == digits.len());
    if !fits || parts.windows(2).any(|p| p[0] >= p[1]) {
        return not(at, Rule::F1, format!("`{key}` must name one level, or digits of one level, the outermost first, each once"));
    }
    Ok(ReduceGroup::Level { level: level.clone(), parts })
}

fn level_or_stage(key: &'static str, i: &mut &str) -> Res<ReduceGroup> {
    let group = level_group(key, i)?;
    let ReduceGroup::Level { level, parts } = &group else { return Ok(group) };
    if !parts.is_empty() {
        return Ok(group);
    }
    let level = level.clone();
    let at = *i;
    let set = delimited("{", cut_err(list(" ", num)), cut_err(text("}")));
    let sets: Option<Vec<_>> = after("[", repeat(0.., set)).parse_next(i)?;
    match sets {
        None => Ok(group),
        Some(sets) if sets.is_empty() => not(at, Rule::F1, format!("`{key}={level}[…]` has no groups")),
        Some(sets) => text("]").value(ReduceGroup::Stage { level, sets }).parse_next(i),
    }
}

/// ` group=pod·node from=0·1 to=1·0`.
fn hops(i: &mut &str) -> Res<Vec<Hop>> {
    let at = i.trim_start();
    let digits = field(" group=", list("·", digit)).parse_next(i)?;
    let from: Vec<usize> = field(" from=", list("·", num)).parse_next(i)?;
    let to: Vec<usize> = field(" to=", list("·", num)).parse_next(i)?;
    if from.len() != digits.len() || to.len() != digits.len() {
        return not(at, Rule::F1, format!("`group`, `from` and `to` of `send` have different lengths ({}, {}, {})", digits.len(), from.len(), to.len()));
    }
    Ok(digits.into_iter().zip(from).zip(to).map(|((digit, from), to)| Hop { digit, from, to }).collect())
}

/// `l:3` or `l:16..31`, without `ahead=`.
fn rounds(i: &mut &str) -> Res<Rounds> {
    let (name, _) = (name("the name of a loop"), text(":")).parse_next(i)?;
    let at = *i;
    if i.starts_with("..") {
        return not(at, Rule::F1, format!("the number of rounds of `{name}` must be a number; one that is known only when the program starts is not supported yet"));
    }
    let n: usize = num(i)?;
    let Some(last) = after("..", num).parse_next(i)? else { return Ok(Rounds { name, first: 0, count: n, ahead: 0 }) };
    let count = usize::checked_sub(last, n).and_then(|d| d.checked_add(1));
    match count {
        Some(count) if n > 0 => Ok(Rounds { name, first: n, count, ahead: 0 }),
        Some(count) => not(at, Rule::F1, format!("a loop that begins at 0 is written with the number of rounds: `{name}:{count}`")),
        None => not(at, Rule::F1, format!("the last number of a loop must not be below the first: `{n}..{last}`")),
    }
}

fn renaming(i: &mut &str) -> Res<Attr> {
    if opt("{").parse_next(i)?.is_none() {
        let (from, _, to) = (axis_name, text("→"), axis_name).parse_next(i)?;
        return Ok(Attr::Renaming { from, to, range: None });
    }
    let (from, _, to, _) = (axis_name, text(" → "), axis_name, text(":")).parse_next(i)?;
    let at = *i;
    let of = axis_name(i)?;
    if of != from {
        return not(at, Rule::F1, format!("the new axis `{to}` takes its size from `{of}`, but the renamed axis is `{from}`"));
    }
    let range = match after(" ≤ ", bound).parse_next(i)? {
        Some(b) => Range::UpTo(b),
        None => {
            text(" | ").parse_next(i)?;
            let at = *i;
            let conds = list(" ∧ ", |i: &mut _| cond(&from, &to, i)).parse_next(i)?;
            let same = conds.iter().filter(|c| matches!(c, Cond::Same { .. })).count();
            if same > 1 || conds.len() - same > 1 {
                return not(at, Rule::F1, "the same kind of range condition appears twice".to_string());
            }
            Range::Where(conds)
        }
    };
    text("}").parse_next(i)?;
    Ok(Attr::Renaming { from, to, range: Some(range) })
}

fn cond(from: &Name, to: &Name, i: &mut &str) -> Res<Cond> {
    let at = *i;
    let first = axis_name(i)?;
    if let Some(b) = after(" ≤ ", bound).parse_next(i)? {
        if first != *to {
            return not(at, Rule::F1, format!("the left side of a range condition must be the new axis `{to}`: `{first}`"));
        }
        return Ok(Cond::UpTo(b));
    }
    if first.as_str() != "same" {
        return not(at, Rule::F1, format!("unknown range condition `{first}`"));
    }
    let (_, dim, _) = (text(" "), name("axis name of `same`"), text("(")).parse_next(i)?;
    let at = *i;
    let (a, _, b, _) = (axis_name, text(", "), axis_name, text(")")).parse_next(i)?;
    let new_first = a == *to && b == *from;
    if !new_first && !(a == *from && b == *to) {
        return not(at, Rule::F1, format!("the two axes of `same {dim}(…)` must be `{from}` and `{to}`: `{a}`, `{b}`"));
    }
    Ok(Cond::Same { dim, new_first })
}

fn bound(i: &mut &str) -> Res<Bound> {
    let n = name("end of a range").parse_next(i)?;
    Ok(match after("[", terminated(axis_name, text("]"))).parse_next(i)? {
        None => Bound::Axis(n),
        Some(axis) => Bound::Table { table: n, axis },
    })
}
