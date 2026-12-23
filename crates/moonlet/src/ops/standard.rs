//! The compute instructions that are always there.

use super::for_tools::MOVED;
use super::rules::append;
use super::{regroup, Attr, AttrKind, Elems, Fate, ForTools, InParts, Muls, Op, OpDef, PartialInputs, Syntax};
use crate::types::{Axis, Name, Size, Type};
use crate::dtype::{DTypes, Precision};
use crate::parse::Signs;
use crate::rule::Rule;
use crate::verify::{Expected, State, Stored, Transfer};

/// Those that the axis rules describe, one `op` line each. SPEC 3.3 shows the same lines.
const BY_AXIS_RULES: &str = include_str!("standard.ops");

fn read(text: &str) -> OpDef {
    OpDef::of_text(text, &DTypes::standard(), Signs::One).unwrap_or_else(|e| panic!("{e}"))
}

/// What a line of `standard.ops` cannot say. Nothing here is about how an axis can be split.
fn with_the_rest(d: OpDef) -> OpDef {
    match d.name() {
        "matmul" | "mul" => OpDef { partial: PartialInputs::Multiplied, ..d },
        "add" => OpDef { partial: PartialInputs::Added, ..d },
        "rotate_half" => OpDef { also: Some(even), ..d },
        "convert" => OpDef { elems: Elems::Written, ..d },
        "select" => OpDef { also: Some(has_entry), elems: Elems::Kept, ..d },
        _ => d,
    }
}

/// What only tools ask. An instruction that is not here does divisions, roots or exponentials.
fn for_tools(name: &str) -> ForTools {
    let computed = |muls| ForTools { muls, ..ForTools::default() };
    match name {
        "matmul" => computed(Muls::PerCombination),
        "mul" => computed(Muls::PerCellWritten),
        "sumsq" => computed(Muls::PerCellRead),
        "add" => computed(Muls::None),
        "rmsnorm" => ForTools { parts: Some(InParts { sum: "sumsq", apply: "rmsnorm_apply", suffix: "ss", zeros: true }), ..ForTools::default() },
        "rotate_half" | "lookup" => ForTools { exact: true, ..computed(Muls::None) },
        "convert" => ForTools { cells_of: Some(0), ..computed(Muls::None) },
        "copy" | "rename" | "unflatten" | "flatten" | "select" | "pad" | "trim" => MOVED,
        _ => ForTools::default(),
    }
}

/// One with a rule in code. `broken`: the rules of SPEC 3.3 to report, for the inputs and for the results.
fn def(text: &str, broken: (Rule, Rule)) -> OpDef {
    OpDef { broken, ..read(text) }
}

/// Adds an attribute that the text of a definition cannot say.
fn and(mut d: OpDef, key: &'static str, kind: AttrKind) -> OpDef {
    d.syntax = d.syntax.attr(key, kind);
    d
}

pub(super) fn all() -> Vec<OpDef> {
    use Rule::{FL1, FL2, LK1, LK2, ME2, PD1, PD2, RA1, RA2, RN1, RN2, SS1, SS2, TR1, TR2, UF1, UF2};
    let elems = |d: OpDef, elems| OpDef { elems, ..d };
    let bare = |d: OpDef| OpDef { syntax: Syntax { bare: true, ..d.syntax }, ..d };
    let coded = vec![
        // the rules say the same, but it is wrong to use this if the axis is not split
        def("sumsq x{*, over} → {*} sum over", (SS1, SS2)).with_code(sumsq),
        def("rmsnorm_apply x{*, over}, sum{*} n=number eps=decimal → {*, over} keep over", (RA1, RA2)).with_code(rmsnorm_apply),
        elems(def("copy x{*} → {*}", (ME2, ME2)).with_code(copy), Elems::Kept),
        elems(and(def("rename x{*} → {*}", (RN1, RN2)), "", AttrKind::Renaming).with_code(rename).with_fate(renamed), Elems::Kept),
        elems(and(def("unflatten x{*} → {*}", (UF1, UF2)), "", AttrKind::Unflatten).with_code(regroup::unflatten).with_fate(regroup::fate), Elems::Regrouped),
        elems(and(def("flatten x{*} → {*}", (FL1, FL2)), "", AttrKind::Flatten).with_code(regroup::flatten).with_fate(regroup::fate), Elems::Regrouped),
        elems(def("lookup table{*, axis}, ids{*} → {*} sum axis", (LK1, LK2)).with_code(lookup).with_fate(looked_up), Elems::Before(1)),
        elems(bare(and(and(def("pad x{*, axis} → {*, axis} whole axis", (PD1, PD2)), "", AttrKind::Resize), "value", AttrKind::Number)).with_code(pad), Elems::Kept),
        elems(bare(def("trim x{*, axis} → {*, axis} whole axis", (TR1, TR2))).with_code(trim).with_fate(trimmed), Elems::Kept),
    ];
    let by_axis_rules = BY_AXIS_RULES.lines().map(|l| with_the_rest(read(l.strip_prefix("op ").expect("a line of standard.ops begins with op"))));
    by_axis_rules.chain(coded).map(|d| (for_tools(d.name()), d)).map(|(t, d)| d.with(t)).collect()
}

/// An axis that is split or padded breaks OP1, so its size does not matter here.
fn even(c: &Op, made: &[&Type], t: &mut Transfer) {
    let Ok(axis) = c.axis("axis") else { return };
    match made[0].axes.iter().find(|a| a.name == *axis && a.is_whole()).map(|a| a.size) {
        Some(Size::Exact(n)) if n % 2 == 1 => t.bad(Rule::PM3, format!("{axis} has {n} cells, but only an even number can be cut into two halves")),
        Some(size @ Size::UpTo(_)) => t.bad(Rule::PM3, format!("{} can have an odd number of cells, and only an even number can be cut into two halves", Axis { name: axis.clone(), size, split: vec![] })),
        _ => {}
    }
}

/// An axis that is split or padded breaks OP1.
fn has_entry(c: &Op, made: &[&Type], t: &mut Transfer) {
    let (Ok(axis), Ok(index)) = (c.axis("axis"), c.number("index")) else { return };
    match made[0].axes.iter().find(|a| a.name == *axis).map(|a| a.size) {
        Some(Size::Exact(n)) if index >= n as u64 => t.bad(Rule::SL1, format!("{axis} has the entries 0 to {}, so there is no {index}", n.saturating_sub(1))),
        Some(size) if size.bound().is_some() => t.bad(Rule::SL1, format!("the size of {axis} is known only when the program starts, so it may have no entry {index}")),
        _ => {}
    }
}

/// Also of a partial sum: nothing is computed.
fn copy(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    t.read(&c.operands[0], made[0]).map(Expected::Exact)
}

fn sumsq(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let over = c.axis("over").ok()?;
    let mut s = t.whole(&c.operands[0], made[0])?;
    let Some(i) = s.axes.iter().position(|a| a.name == *over && !a.split.is_empty()) else {
        t.bad(Rule::SS1, format!("over={over} must be an axis that is split in the input: {s}"));
        return None;
    };
    s.partial = s.axes.remove(i).split;
    Some(Expected::Exact(s))
}

fn rmsnorm_apply(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let (over, n) = (c.axis("over").ok()?, c.number("n").ok()?);
    let (s, ss) = (t.whole(&c.operands[0], made[0]), t.whole(&c.operands[1], made[1]));
    let (mut s, ss) = (s?, ss?);
    match s.axis(over).map(|a| a.size) {
        None => t.bad(Rule::RA1, format!("over={over} is not an axis of the input: {s}")),
        Some(size) => {
            let want = State { axes: s.axes.iter().filter(|a| a.name != *over).cloned().collect(), elem: Stored::Any, partial: vec![], owner: vec![] };
            if !want.same_shape(&ss) {
                t.bad(Rule::RA1, format!("the sum of squares must have the type of x without {over}, {want}, found {ss}"));
            }
            if let Some(k) = size.actual() && k as u64 != n {
                t.bad(Rule::RA3, format!("n must be the actual size of {over}, {k}, found {n}"));
            }
            if let Some(max) = size.bound() {
                t.bad(Rule::RA3, format!("n must be the actual size of {over}, which is known only when the program starts (at most {max}), found {n}"));
            }
        }
    }
    s.owner = t.owners(&s, &ss);
    Some(Expected::Exact(s))
}

fn rename(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let Attr::Renaming { from, to, range } = &c.attrs[0] else { return None };
    if range.is_some() {
        return Some(Expected::Outside("the range condition of rename"));
    }
    let mut s = t.whole(&c.operands[0], made[0])?;
    if s.axis(from).is_none() || s.axis(to).is_some() {
        t.bad(Rule::RN1, format!("{from} must be in the input and {to} must not: {s}"));
        return None;
    }
    for a in s.axes.iter_mut().filter(|a| a.name == *from) {
        a.name = to.clone();
    }
    Some(Expected::Exact(s))
}

fn renamed(c: &Op, _: usize, axis: &Name) -> Fate {
    match &c.attrs[0] {
        Attr::Renaming { from, to, .. } if from == axis => Fate::Stays(to.clone()),
        _ => Fate::Stays(axis.clone()),
    }
}

fn lookup(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    let numbers = &made[1].elem;
    if numbers.dtype.precision() != Precision::Whole {
        t.bad(Rule::LK3, format!("ids are row numbers, so their element type must be one of whole numbers, such as i32, but {} is {numbers}", c.operands[1].value));
    }
    let (table, ids) = (t.whole(&c.operands[0], made[0]), t.whole(&c.operands[1], made[1]));
    let (mut table, ids) = (table?, ids?);
    let Some(i) = table.axes.iter().position(|a| a.name == *axis) else {
        t.bad(Rule::LK1, format!("axis={axis} must be an axis of the table: {table}"));
        return None;
    };
    t.no_clash(&table, &ids, Rule::LK1);
    let owner = t.owners(&table, &ids);
    // a device contributes 0 for rows that it does not hold
    let partial = table.axes.remove(i).split;
    Some(Expected::Exact(State { axes: append(ids.axes, table.axes), elem: Stored::Any, partial, owner }))
}

fn looked_up(c: &Op, operand: usize, axis: &Name) -> Fate {
    if operand == 0 && c.axis("axis").is_ok_and(|a| a == axis) { Fate::Dropped } else { Fate::Stays(axis.clone()) }
}

fn pad(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let (axis, value) = (c.axis("axis").ok()?, c.number("value").ok()?);
    let (before, after) = match *c.attr("").ok()? {
        Attr::Resize { from, to } => (Size::Exact(from), Size::Padded { actual: from, to, value }),
        Attr::ResizeUpTo { max, parts } => (Size::UpTo(max), Size::PaddedUpTo { max, parts, value }),
        _ => return None,
    };
    let mut s = State::of(made[0]);
    let ok = s.partial.is_empty() && s.axis(axis).is_some_and(|a| a.is_whole());
    if !ok {
        t.bad(Rule::PD1, format!("the axis to pad, {axis}, must be neither split nor padded, and the value must not be a partial sum: {s}"));
        return None;
    }
    for a in s.axes.iter_mut().filter(|a| a.name == *axis) {
        if a.size != Size::Unknown && a.size != before {
            let from = Axis { size: before, ..a.clone() };
            t.bad(Rule::PD1, format!("the size before padding, {from}, differs from {a} in the input"));
        }
        a.size = after;
    }
    let may_split = s.axes.iter().filter(|a| a.is_padded() && a.split.is_empty()).map(|a| a.name.clone()).collect();
    Some(Expected::Pad { state: s, may_split })
}

fn trim(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    let mut s = State::of(made[0]);
    if !s.partial.is_empty() {
        t.bad(Rule::O3, format!("a partial sum must be reduced before it is read: {s}"));
        return None;
    }
    if !s.axis(axis).is_some_and(|a| a.is_padded() && a.split.is_empty()) {
        t.bad(Rule::TR1, format!("the axis to trim, {axis}, must be padded and not split: {s}"));
        return None;
    }
    for a in s.axes.iter_mut().filter(|a| a.name == *axis) {
        a.size = match a.size {
            Size::Padded { actual, .. } => Size::Exact(actual),
            Size::PaddedUpTo { max, .. } => Size::UpTo(max),
            other => other,
        };
    }
    Some(Expected::Exact(s))
}

fn trimmed(c: &Op, _: usize, axis: &Name) -> Fate {
    if c.axis("axis").is_ok_and(|a| a == axis) { Fate::Dropped } else { Fate::Stays(axis.clone()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test]
    fn all_definitions_can_be_read() {
        assert!(!all().is_empty()); // it panics if one cannot be read
    }

    /// Entries that are not looked up are not in the result, so padding along them does not matter.
    #[test_case(0, "a" => Fate::Dropped; "the axis of the table that is looked up")]
    #[test_case(0, "b" => Fate::Stays(Name::new("b").unwrap()); "another axis of the table")]
    #[test_case(1, "c" => Fate::Stays(Name::new("c").unwrap()); "an axis of the numbers")]
    #[test_case(1, "a" => Fate::Stays(Name::new("a").unwrap()); "an axis of the numbers with the name of that of the table")]
    fn what_becomes_of_the_axes_of_lookup(operand: usize, axis: &str) -> Fate {
        looked_up(&"lookup x[a, b], y[c] axis=a".parse().unwrap(), operand, &Name::new(axis).unwrap())
    }
}
