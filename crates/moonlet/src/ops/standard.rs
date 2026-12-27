use super::for_tools::MOVED;
use super::rules::append;
use super::{Attr, AttrKind, Axes, Elems, ForTools, InParts, Muls, Op, OpDef, Syntax};
use crate::types::{Axis, Name, Size, Type};
use crate::dtype::DTypes;
use crate::parse::Signs;
use crate::rule::Rule;
use crate::verify::{join, Expected, InferredResult, State, Stored};
use crate::text::counted::counted;

/// One `op` line each. SPEC 3.3 shows the same lines.
const BY_AXIS_RULES: &str = include_str!("standard.ops");

fn read(text: &str) -> OpDef {
    OpDef::of_text(text, &DTypes::standard(), Signs::One).unwrap_or_else(|e| panic!("{e}"))
}

/// An instruction that is not here does divisions, roots or exponentials.
fn for_tools(name: &str) -> ForTools {
    let computed = |muls| ForTools { muls, ..ForTools::default() };
    match name {
        "matmul" => computed(Muls::PerCombination),
        "mul" | "scale" => computed(Muls::PerCellWritten),
        "sumsq" => computed(Muls::PerCellRead),
        "add" | "sub" | "sum" | "offset" | "clamp_min" | "clamp_max" => computed(Muls::None),
        "rmsnorm" => ForTools { parts: Some(InParts { sum: "sumsq", apply: "rmsnorm_apply", suffix: "ss" }), ..ForTools::default() },
        "lookup" => ForTools { exact: true, picked_from: Some(0), ..computed(Muls::None) },
        "rotate_half" | "update" | "causal_inf" | "causal_zero" | "maximum" | "minimum" | "amax" | "join" | "topk" => ForTools { exact: true, ..computed(Muls::None) },
        "convert" => ForTools { cells_of: Some(0), ..computed(Muls::None) },
        "copy" | "rename" | "unflatten" | "flatten" | "select" | "cut" | "pad" | "trim" => MOVED,
        _ => ForTools::default(),
    }
}

/// `broken`: the rules of SPEC 3.3 to report, for the inputs and for the results.
fn def(text: &str, broken: (Rule, Rule)) -> OpDef {
    OpDef { broken, ..read(text) }
}

impl OpDef {
    /// What a line of `standard.ops` cannot say. Nothing here is about how an axis can be split.
    fn with_the_rest(self) -> OpDef {
        match self.name() {
            "rotate_half" => OpDef { also: Some(even), ..self },
            "sqrt" | "reciprocal" => OpDef { also: Some(no_whole_numbers), ..self },
            "convert" => OpDef { elems: Elems::Written, ..self },
            "select" => OpDef { also: Some(has_entry), elems: Elems::Kept, ..self },
            _ => self,
        }
    }

    /// Adds an attribute that the text of a definition cannot say.
    fn and(mut self, key: &'static str, kind: AttrKind) -> OpDef {
        self.syntax = self.syntax.attr(key, kind);
        self
    }
}

pub(super) fn all() -> Vec<OpDef> {
    use Rule::{CT1, CT2, FL1, FL2, JN1, JN2, LK1, LK2, ME2, PD1, PD2, RA1, RA2, RN1, RN2, TR1, TR2, UD1, UD2, UF1, UF2};
    let elems = |d: OpDef, elems| OpDef { elems, ..d };
    let regroups = |text, broken, kind| OpDef { axes: Axes::Regroup, elems: Elems::Regrouped, ..def(text, broken).and("", kind) };
    let filling = |text, also| OpDef { also: Some(also), ..elems(read(text), Elems::AllBut(&[1, 2])) };
    let bare = |d: OpDef| OpDef { syntax: Syntax { bare: true, ..d.syntax }, ..d };
    let several = |d: OpDef| OpDef { syntax: d.syntax.or_more(), ..d };
    let coded = vec![
        def("rmsnorm_apply x{*, over}, sum{*} eps=decimal → {*, over} keep over", (RA1, RA2)).with_code(rmsnorm_apply),
        elems(def("copy x{*} → {*} linear x", (ME2, ME2)), Elems::Kept),
        regroups("rename x{*} → {*}", (RN1, RN2), AttrKind::Renaming),
        regroups("unflatten x{*} → {*}", (UF1, UF2), AttrKind::Unflatten),
        regroups("flatten x{*} → {*}", (FL1, FL2), AttrKind::Flatten),
        elems(def("cut x{*} → {*}", (CT1, CT2)).and("", AttrKind::Cut).and("from", AttrKind::Number).with_code(Op::cut), Elems::Cut),
        elems(several(def("join a{*}, b{*} → {*}", (JN1, JN2)).and("", AttrKind::Join)).with_code(Op::join), Elems::Joined),
        elems(def("lookup table{*, axis}, ids{*} → {*} sum axis", (LK1, LK2)).with_code(lookup), Elems::AllBut(&[1])),
        elems(def("update table{*, axis}, ids{*}, value{*} → {*, axis} keep axis", (UD1, UD2)).with_code(update), Elems::AllBut(&[1])),
        filling("causal_inf s{*}, pos{*}, t{*} → {*}", |_, made, t| {
            numbers_of_entries(made, t);
            if made[0].elem.is_whole_numbers() {
                t.bad(Rule::DT5, format!("`causal_inf` writes −∞, which `{}` does not have", made[0].elem));
            }
        }),
        filling("causal_zero s{*}, pos{*}, t{*} → {*} linear s", |_, made, t| numbers_of_entries(made, t)),
        elems(bare(def("pad x{*, axis} → {*, axis} whole axis", (PD1, PD2)).and("", AttrKind::Resize)).with_code(pad), Elems::Kept),
        elems(bare(def("trim x{*, axis} → {*, axis} whole axis", (TR1, TR2))).with_code(trim), Elems::Kept),
    ];
    let by_axis_rules = BY_AXIS_RULES.lines().map(|l| read(l.strip_prefix("op ").expect("a line of standard.ops begins with op")).with_the_rest());
    by_axis_rules.chain(coded).map(|d| (for_tools(d.name()), d)).map(|(t, d)| d.with(t)).collect()
}

/// An axis that is split or padded breaks OP1, so its size does not matter here.
fn even(c: &Op, made: &[&Type], t: &mut InferredResult) {
    let Ok(axis) = c.axis("axis") else { return };
    match made[0].axes.iter().find(|a| a.name == *axis && a.is_whole()).map(|a| a.size) {
        Some(Size::Exact(n)) if n % 2 == 1 => t.bad(Rule::PM3, format!("`{axis}` has {}, but only an even number can be cut into two halves", counted(n, "cell"))),
        Some(size @ Size::UpTo(_)) => t.bad(Rule::PM3, format!("`{}` can have an odd number of cells, and only an even number can be cut into two halves", Axis { name: axis.clone(), size, split: vec![] })),
        _ => {}
    }
}

/// A root or `1 / x` need not be whole, and nothing rounds to a whole number.
fn no_whole_numbers(c: &Op, made: &[&Type], t: &mut InferredResult) {
    let elem = &made[0].elem;
    if elem.is_whole_numbers() {
        t.bad_with(Rule::DT5, format!("the {} of a whole number need not be one, and `{}` is `{elem}`", if c.mnemonic() == "sqrt" { "root" } else { "reciprocal" }, c.operands[0].value), "convert it to a floating-point type, and read what that makes".to_string());
    }
}

/// An axis that is split or padded breaks OP1.
fn has_entry(c: &Op, made: &[&Type], t: &mut InferredResult) {
    let (Ok(axis), Ok(index)) = (c.axis("axis"), c.number("index")) else { return };
    match made[0].axes.iter().find(|a| a.name == *axis).map(|a| a.size) {
        Some(Size::Exact(n)) if index >= n as u64 => t.bad(Rule::SL1, format!("`{axis}` has the entries 0 to {}, so there is no {index}", n.saturating_sub(1))),
        Some(size) if size.bound().is_some() => t.bad(Rule::SL1, format!("the size of `{axis}` is known only when the program starts, so it may have no entry {index}")),
        _ => {}
    }
}

/// For `causal_inf` and `causal_zero`, which compare the numbers of two entries.
fn numbers_of_entries(made: &[&Type], t: &mut InferredResult) {
    for (name, ty) in ["pos", "t"].iter().zip(&made[1..]).filter(|(_, ty)| !ty.elem.is_whole_numbers()) {
        t.bad(Rule::DT5, format!("`{name}` has numbers of entries, so its element type must be one of whole numbers, such as `i32`, and not `{}`", ty.elem));
    }
}

/// The axis rules would allow a sum of squares that has other axes than `x`, so that is looked at here.
fn rmsnorm_apply(c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
    let over = c.axis("over").ok()?;
    let (s, ss) = (t.whole(&c.operands[0], made[0]), t.whole(&c.operands[1], made[1]));
    let (mut s, ss) = (s?, ss?);
    if s.axis(over).is_none() {
        t.no_axis(Rule::RA1, format!("`over={over}` is not an axis of the input: `{s}`"), ("over", over), s.axes.iter().map(|a| &a.name));
    } else {
        let want = State { axes: s.axes.iter().filter(|a| a.name != *over).cloned().collect(), elem: Stored::Any, partial: vec![], owner: vec![] };
        if !want.same_shape(&ss) {
            t.bad(Rule::RA1, format!("the sum of squares must have the type of `x` without `{over}`, `{want}`, found `{ss}`"));
        }
    }
    s.owner = t.owners(&s, &ss);
    Some(Expected::Exact(s))
}

fn lookup(c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    whole_numbers(c, made, t, Rule::LK3);
    let (table, ids) = (t.whole(&c.operands[0], made[0]), t.whole(&c.operands[1], made[1]));
    let (mut table, ids) = (table?, ids?);
    let Some(i) = table.axes.iter().position(|a| a.name == *axis) else {
        t.no_axis(Rule::LK1, format!("`axis={axis}` must be an axis of the table: `{table}`"), ("axis", axis), table.axes.iter().map(|a| &a.name));
        return None;
    };
    if ids.axis(axis).is_some() {
        t.bad_with(Rule::LK1, format!("the ids must not have the axis that is looked up, `{axis}`, because its name would mean two axes: `{ids}`"), "rename the axis of the ids before".to_string());
        return None;
    }
    t.no_clash(&table, &ids, Rule::LK1);
    let owner = t.owners(&table, &ids);
    // a device contributes 0 for rows that it does not hold
    let partial = table.axes.remove(i).split;
    t.same_axes(&table, &ids, Rule::LK1);
    Some(Expected::Exact(State { axes: append(ids.axes, table.axes), elem: Stored::Any, partial, owner }))
}

/// The second operand holds numbers of rows.
fn whole_numbers(c: &Op, made: &[&Type], t: &mut InferredResult, rule: Rule) {
    let numbers = &made[1].elem;
    if !numbers.is_whole_numbers() {
        t.bad(rule, format!("ids are row numbers, so their element type must be one of whole numbers, such as `i32`, but `{}` is `{numbers}`", c.operands[1].value));
    }
}

/// Every device writes the rows that it holds, so it has to know all numbers and all that is written there.
fn update(c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    whole_numbers(c, made, t, Rule::UD3);
    let [table, ids, value] = [0, 1, 2].map(|k| t.whole(&c.operands[k], made[k]));
    let (mut table, ids, value) = (table?, ids?, value?);
    if table.axis(axis).is_none() {
        t.no_axis(Rule::UD1, format!("`axis={axis}` must be an axis of the table: `{table}`"), ("axis", axis), table.axes.iter().map(|a| &a.name));
        return None;
    }
    if let Some((what, s)) = [("ids", &ids), ("value", &value)].into_iter().find(|(_, s)| s.axis(axis).is_some()) {
        t.bad_with(Rule::UD1, format!("the {what} must not have the axis that is written along, `{axis}`, because its name would mean two axes: `{s}`"), "rename the axis there before".to_string());
        return None;
    }
    let want = append(ids.axes.clone(), table.axes.iter().filter(|a| a.name != *axis).cloned().collect());
    if want.len() != value.axes.len() || want.iter().any(|a| value.axis(&a.name).is_none()) {
        let names = join(want.iter().map(|a| &a.name));
        t.bad(Rule::UD1, format!("the value to write must have the axes of the ids and those of the table without `{axis}`, `[{names}]`: `{value}`"));
        return None;
    }
    for (a, b) in [(&table, &ids), (&table, &value), (&ids, &value)] {
        t.match_axes(a, b, Rule::UD1);
    }
    if let Some(a) = ids.axes.iter().find(|a| table.axis(&a.name).is_none() && !a.split.is_empty()) {
        t.bad(Rule::UD1, format!("`{a}` must not be split: a device would not know what the others write into the rows that it holds"));
    }
    table.owner = t.owners(&table, &ids);
    table.owner = t.owners(&table, &value);
    Some(Expected::Exact(table))
}

/// Says that `axis` is wrong, and which axes would fit if it is not there. It can also be there, and not be as it has to.
fn misnamed(t: &mut InferredResult, rule: Rule, detail: String, axis: &Name, s: &State, fits: impl Fn(&Axis) -> bool) {
    let others = s.axes.iter().filter(|a| s.axis(axis).is_none() && fits(a)).map(|a| &a.name);
    t.no_axis(rule, detail, ("axis", axis), others);
}

fn pad(c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    let (before, after) = match *c.attr("").ok()? {
        Attr::Resize { from, to } => (Size::Exact(from), Size::Padded { actual: from, to }),
        Attr::ResizeUpTo { max, parts } => (Size::UpTo(max), Size::PaddedUpTo { max, parts }),
        _ => return None,
    };
    let mut s = State::of(made[0]);
    let ok = s.partial.is_empty() && s.axis(axis).is_some_and(|a| a.is_whole());
    if !ok {
        let detail = format!("the axis to pad, `{axis}`, must be neither split nor padded, and the value must not be a partial sum: `{s}`");
        misnamed(t, Rule::PD1, detail, axis, &s, |a| a.is_whole());
        return None;
    }
    for a in s.axes.iter_mut().filter(|a| a.name == *axis) {
        if a.size != Size::Unknown && a.size != before {
            let from = Axis { size: before, ..a.clone() };
            t.bad(Rule::PD1, format!("the size before padding, {from}, differs from `{a}` in the input"));
        }
        a.size = after;
    }
    let may_split = s.axes.iter().filter(|a| a.is_padded() && a.split.is_empty()).map(|a| a.name.clone()).collect();
    Some(Expected::Pad { state: s, may_split })
}

fn trim(c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
    let axis = c.axis("axis").ok()?;
    let mut s = State::of(made[0]);
    if !s.partial.is_empty() {
        t.unsummed(&c.operands[0], &s);
        return None;
    }
    if !s.axis(axis).is_some_and(|a| a.is_padded() && a.split.is_empty()) {
        let detail = format!("the axis to trim, `{axis}`, must be padded and not split: `{s}`");
        misnamed(t, Rule::TR1, detail, axis, &s, |a| a.is_padded() && a.split.is_empty());
        return None;
    }
    for a in s.axes.iter_mut().filter(|a| a.name == *axis) {
        a.size = a.size.without_padding();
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
    #[test_case("v, b/chip", "{v:8, b:4/chip} f64", "b", "{b:4} i32" => "LK1 axis `b` must have the same size and split in both inputs, found `b:4/chip` and `b:4`"; "only the table is split")]
    #[test_case("v, b", "{v:8, b:4} f64", "b/chip", "{b:4/chip} i32" => "LK1 axis `b` must have the same size and split in both inputs, found `b:4` and `b:4/chip`"; "only the ids are split")]
    #[test_case("v, b", "{v:8, b:4} f64", "b", "{b:3} i32" => "LK1 axis `b` must have the same size and split in both inputs, found `b:4` and `b:3`"; "other sizes")]
    #[test_case("v, b/chip", "{v:8, b:4} f64", "b/chip", "{b:4/chip} i32" => ""; "the table is cut on this line")]
    #[test_case("v/chip, b", "{v:8/chip, b:4} f64", "v, b", "{v:2, b:4} i32" => "LK1 the ids must not have the axis that is looked up, `v`, because its name would mean two axes: `{v:2, b:4} i32` / rename the axis of the ids before"; "the axis that is looked up")]
    fn axes_of_lookup(table: &str, types: &str, ids: &str, numbers: &str) -> String {
        says(&format!("lookup T[{table}], i[{ids}] axis=v"), &[types, numbers])
    }

    /// The result, or what is wrong.
    fn says(op: &str, types: &[&str]) -> String {
        let types: Vec<Type> = types.iter().map(|t| t.parse().unwrap()).collect();
        let t = op.parse::<Op>().unwrap().infer_result(&types.iter().collect::<Vec<_>>());
        t.broken.iter().map(|r| format!("{} {}{}", r.rule, r.detail, r.help.as_ref().map_or(String::new(), |h| format!(" / {h}")))).collect::<Vec<_>>().join(", ")
    }

    #[test_case("pad x axis=ad 4→6", "{ab:4/chip, ac:4} f64" => "PD1 the axis to pad, `ad`, must be neither split nor padded, and the value must not be a partial sum: `{ab:4/chip, ac:4} f64` / did you mean `axis=ac`?"; "a name like that of an axis that can be padded")]
    #[test_case("pad x axis=ab 4→6", "{ab:4/chip, ac:4} f64" => "PD1 the axis to pad, `ab`, must be neither split nor padded, and the value must not be a partial sum: `{ab:4/chip, ac:4} f64`"; "the axis is there and split")]
    fn axes_of_pad(op: &str, ty: &str) -> String {
        says(op, &[ty])
    }

    /// Entries of `c` over `v` are written. The other axes of the table can be split as they like, if the value is split like them.
    #[test_case(["v, h/chip", "t", "t, h/chip"], ["{v:8, h:4/chip} f64", "{t:2} i32", "{t:2, h:4/chip} f64"] => ""; "another axis is split")]
    #[test_case(["v/chip, h", "t", "h, t"], ["{v:8/chip, h:4} f64", "{t:2} i32", "{h:4, t:2} f64"] => ""; "the axis that is written along is split")]
    #[test_case(["v, b/chip", "t, b/chip", "t, b/chip"], ["{v:8, b:4/chip} f64", "{t:2, b:4/chip} i32", "{t:2, b:4/chip} f64"] => ""; "numbers for every b")]
    #[test_case(["v, h/chip", "t", "t, h"], ["{v:8, h:4/chip} f64", "{t:2} i32", "{t:2, h:4} f64"] => "UD1 axis `h` must have the same size and split in both inputs, found `h:4/chip` and `h:4`"; "the value is not split like the table")]
    #[test_case(["v, h", "t/chip", "t/chip, h"], ["{v:8, h:4} f64", "{t:2/chip} i32", "{t:2/chip, h:4} f64"] => "UD1 `t:2/chip` must not be split: a device would not know what the others write into the rows that it holds"; "the numbers are split")]
    #[test_case(["v, h", "t", "t"], ["{v:8, h:4} f64", "{t:2} i32", "{t:2} f64"] => "UD1 the value to write must have the axes of the ids and those of the table without `v`, `[t · h]`: `{t:2} f64`"; "an axis is missing")]
    #[test_case(["v, h", "t", "t, h, k"], ["{v:8, h:4} f64", "{t:2} i32", "{t:2, h:4, k:3} f64"] => "UD1 the value to write must have the axes of the ids and those of the table without `v`, `[t · h]`: `{t:2, h:4, k:3} f64`"; "one too many")]
    #[test_case(["u, h", "t", "t, h"], ["{u:8, h:4} f64", "{t:2} i32", "{t:2, h:4} f64"] => "UD1 `axis=v` must be an axis of the table: `{u:8, h:4} f64`"; "no such axis")]
    #[test_case(["v, h", "v", "v, h"], ["{v:8, h:4} f64", "{v:2} i32", "{v:2, h:4} f64"] => "UD1 the ids must not have the axis that is written along, `v`, because its name would mean two axes: `{v:2} i32` / rename the axis there before"; "the axis is in the ids")]
    #[test_case(["v, h", "t", "t, h"], ["{v:8, h:4} f64", "{t:2} f64", "{t:2, h:4} f64"] => "UD3 ids are row numbers, so their element type must be one of whole numbers, such as `i32`, but `i` is `f64`"; "numbers that are not whole")]
    #[test_case(["v, h", "t", "t, h"], ["{v:8, h:4} f64 +chip", "{t:2} i32", "{t:2, h:4} f64"] => "O3 `T` is a partial sum and must be reduced before it is read: `{v:8, h:4} f64 +chip`"; "a partial sum")]
    fn axes_of_update(read: [&str; 3], types: [&str; 3]) -> String {
        says(&format!("update T[{}], i[{}], x[{}] axis=v", read[0], read[1], read[2]), &types)
    }
}
