//! The compute instructions that are always there.

use super::for_tools::MOVED;
use super::rules::append;
use super::{Attr, AttrKind, Axes, Elems, ForTools, InParts, Muls, Op, OpDef, PartialInputs, Syntax};
use crate::types::{Axis, Size, Type};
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
        "rmsnorm" => ForTools { parts: Some(InParts { sum: "sumsq", apply: "rmsnorm_apply", suffix: "ss" }), ..ForTools::default() },
        "rotate_half" | "lookup" => ForTools { exact: true, ..computed(Muls::None) },
        "convert" => ForTools { cells_of: Some(0), ..computed(Muls::None) },
        "copy" | "rename" | "unflatten" | "flatten" | "select" | "pad" | "trim" => MOVED,
        _ => ForTools::default(),
    }
}

/// One that is not in `standard.ops`. `broken`: the rules of SPEC 3.3 to report, for the inputs and for the results.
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
    let regroups = |text, broken, kind| OpDef { axes: Axes::Regroup, elems: Elems::Regrouped, ..and(def(text, broken), "", kind) };
    let bare = |d: OpDef| OpDef { syntax: Syntax { bare: true, ..d.syntax }, ..d };
    let coded = vec![
        // the rules say the same, but it is wrong to use this if the axis is not split
        def("sumsq x{*, over} → {*} sum over", (SS1, SS2)).with_code(sumsq),
        def("rmsnorm_apply x{*, over}, sum{*} n=number eps=decimal → {*, over} keep over", (RA1, RA2)).with_code(rmsnorm_apply),
        elems(def("copy x{*} → {*}", (ME2, ME2)).with_code(copy), Elems::Kept),
        regroups("rename x{*} → {*}", (RN1, RN2), AttrKind::Renaming),
        regroups("unflatten x{*} → {*}", (UF1, UF2), AttrKind::Unflatten),
        regroups("flatten x{*} → {*}", (FL1, FL2), AttrKind::Flatten),
        elems(def("lookup table{*, axis}, ids{*} → {*} sum axis", (LK1, LK2)).with_code(lookup), Elems::Before(1)),
        elems(bare(and(def("pad x{*, axis} → {*, axis} whole axis", (PD1, PD2)), "", AttrKind::Resize)).with_code(pad), Elems::Kept),
        elems(bare(def("trim x{*, axis} → {*, axis} whole axis", (TR1, TR2))).with_code(trim), Elems::Kept),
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
    if ids.axis(axis).is_some() {
        t.bad(Rule::LK1, format!("the ids must not have the axis that is looked up, {axis}, because its name would mean two axes: {ids}; rename it in the ids before"));
        return None;
    }
    t.no_clash(&table, &ids, Rule::LK1);
    let owner = t.owners(&table, &ids);
    // a device contributes 0 for rows that it does not hold
    let partial = table.axes.remove(i).split;
    t.same_axes(&table, &ids, Rule::LK1);
    Some(Expected::Exact(State { axes: append(ids.axes, table.axes), elem: Stored::Any, partial, owner }))
}

fn pad(c: &Op, made: &[&Type], t: &mut Transfer) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    let (before, after) = match *c.attr("").ok()? {
        Attr::Resize { from, to } => (Size::Exact(from), Size::Padded { actual: from, to }),
        Attr::ResizeUpTo { max, parts } => (Size::UpTo(max), Size::PaddedUpTo { max, parts }),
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

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test]
    fn all_definitions_can_be_read() {
        assert!(!all().is_empty()); // it panics if one cannot be read
    }

    /// An axis that both have is one axis, so the one that is looked up can only be in the table.
    #[test_case("v, b/chip", "{v:8, b:4/chip} f64", "t, b/chip", "{t:2, b:4/chip} i32" => ""; "the same pieces")]
    #[test_case("v, b/chip", "{v:8, b:4/chip} f64", "b", "{b:4} i32" => "LK1 axis b must have the same size and split in both inputs, found b:4/chip and b:4"; "only the table is split")]
    #[test_case("v, b", "{v:8, b:4} f64", "b/chip", "{b:4/chip} i32" => "LK1 axis b must have the same size and split in both inputs, found b:4 and b:4/chip"; "only the ids are split")]
    #[test_case("v, b", "{v:8, b:4} f64", "b", "{b:3} i32" => "LK1 axis b must have the same size and split in both inputs, found b:4 and b:3"; "other sizes")]
    #[test_case("v, b/chip", "{v:8, b:4} f64", "b/chip", "{b:4/chip} i32" => ""; "the table is cut on this line")]
    #[test_case("v/chip, b", "{v:8/chip, b:4} f64", "v, b", "{v:2, b:4} i32" => "LK1 the ids must not have the axis that is looked up, v, because its name would mean two axes: {v:2, b:4} i32; rename it in the ids before"; "the axis that is looked up")]
    fn axes_of_lookup(table: &str, types: &str, ids: &str, numbers: &str) -> String {
        let op: Op = format!("lookup T[{table}], i[{ids}] axis=v").parse().unwrap();
        let broken = crate::verify::transfer(&op, &[&types.parse().unwrap(), &numbers.parse().unwrap()]).broken;
        broken.iter().map(|r| format!("{} {}", r.rule, r.detail)).collect::<Vec<_>>().join(", ")
    }
}
