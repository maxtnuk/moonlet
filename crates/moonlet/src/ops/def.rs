use super::{known, Attr, AttrKind, ForTools, Instruction, Instructions, Kind, Op, Syntax, REST};
use crate::types::{FileAxis, Name, ReduceGroup, Type};
use crate::dtype::{DTypes, Elem};
use crate::error::{DefinitionError, ParseReason};
use crate::parse::{op_def, read, Signs};
use crate::rule::Rule;
use crate::ir::decimal::Decimal;
use crate::verify::{Expected, InferredResult, Stored};
use std::fmt;

/// One line of text. The [module](super) explains it.
#[derive(Clone)]
pub struct OpDef {
    pub(crate) syntax: Syntax,
    pub(crate) operands: Vec<Slot>,
    /// At least one.
    pub(crate) results: Vec<Pattern>,
    /// The element type that the text gives each result. Where it gives none, [`Elems`] decides.
    pub(crate) stored: Vec<Option<Elem>>,
    pub(crate) clauses: Vec<Clause>,
    pub(crate) axes: Axes,
    /// Conditions on the inputs besides the rules.
    pub(crate) also: Option<fn(&Op, &[&Type], &mut InferredResult)>,
    pub(crate) elems: Elems,
    pub(crate) for_tools: ForTools,
    /// The rules of SPEC to report: for the inputs, and for the results.
    pub(crate) broken: (Rule, Rule),
}

#[derive(Clone, Copy)]
pub(crate) enum Axes {
    /// A rule for every axis.
    Rules,
    /// The attribute says which axes the result has, as a [`Regroup`](super::Regroup).
    Regroup,
    Code(Code),
}

/// Gets the types of the inputs as they are on the lines that make them. Reports what is wrong with [`InferredResult::bad`]; `None` if no result can
/// be stated. Results after the first go to [`InferredResult::more`].
pub type Code = fn(&Op, &[&Type], &mut InferredResult) -> Option<Expected>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisRule {
    /// Every piece is computed alone, and the result is split the same way.
    Keep,
    /// The axis is summed away: the results of the devices are partial sums.
    Sum,
    /// The axis must be neither split nor padded.
    Whole,
}

/// See SPEC 3.7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Elems {
    /// That of all operands that can be added. If there are none, the line says it.
    Computed,
    /// The same, for all operands but these, which hold only numbers of rows or entries.
    AllBut(&'static [usize]),
    /// The one of the only operand. Nothing is computed.
    Kept,
    /// The same, but the axis along which cells share a scale can be another one.
    Regrouped,
    /// Like [`Kept`](Elems::Kept), with the new name of that axis.
    Cut,
    /// The one of all operands, also if it cannot be added.
    Joined,
    /// Whatever the line says.
    Written,
}

/// `x{*, over}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) name: Name,
    pub(crate) pattern: Pattern,
}

/// `{*, over}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Pattern {
    /// `*`: there can be other axes.
    pub(crate) rest: bool,
    pub(crate) axes: Vec<Var>,
}

/// An axis that an attribute names; with `...`, one or several.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Var {
    pub(crate) key: &'static str,
    pub(crate) many: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Clause {
    /// `whole over`; the key can be `*`.
    Rule(AxisRule, &'static str),
    /// `k ≤ over`: the new axis k takes the place of over and is not longer.
    Replaces { new: &'static str, old: &'static str },
    /// `linear a` or `linear (a, b)`: these operands can be partial sums over a digit, all of them together, if the others have the
    /// same value for all numbers of the digit. The results are partial sums over it then.
    Linear(Vec<&'static str>),
}

impl AttrKind {
    pub(crate) fn fits(self, a: &Attr) -> bool {
        self == match a {
            Attr::Axis(_) => AttrKind::Axis,
            Attr::Axes(_) => AttrKind::Axes,
            Attr::NewAxis { .. } => AttrKind::NewAxis,
            Attr::Number(_) => AttrKind::Number,
            Attr::Decimal(_) => AttrKind::Decimal,
            Attr::Resize { .. } | Attr::ResizeUpTo { .. } => AttrKind::Resize,
            Attr::Rounds(_) => AttrKind::Rounds,
            Attr::Carry(_) => AttrKind::Carry,
            Attr::Renaming { .. } => AttrKind::Renaming,
            Attr::Unflatten { .. } => AttrKind::Unflatten,
            Attr::Flatten { .. } => AttrKind::Flatten,
            Attr::Cut { .. } => AttrKind::Cut,
            Attr::Join { .. } => AttrKind::Join,
            Attr::Group(ReduceGroup::Level { .. }) if self == AttrKind::Level => AttrKind::Level,
            Attr::Group(_) => AttrKind::LevelOrStage,
            Attr::Order(_) => AttrKind::Order,
            Attr::ReduceOp(_) => AttrKind::ReduceOp,
            Attr::ReduceOrder(_) => AttrKind::ReduceOrder,
            // without an entry, the type of the result says it all
            Attr::File(axes) if axes.is_empty() || axes.iter().any(|a| matches!(a, FileAxis::One { .. })) => AttrKind::File,
            Attr::File(_) => return false,
            Attr::Coords(_) => AttrKind::Coords,
            Attr::Hops(_) => AttrKind::Hops,
            Attr::Program(_) => AttrKind::Program,
        }
    }
}

impl Pattern {
    pub(crate) fn has(&self, key: &str) -> bool {
        if key == REST { self.rest } else { self.axes.iter().any(|v| v.key == key) }
    }
}

impl OpDef {
    /// Reads the text after `op ` with the element types of this table.
    pub fn read_with(text: &str, known: &Instructions) -> Result<OpDef, ParseReason> {
        OpDef::of_text(text, known.dtypes(), Signs::One)
    }

    /// Like [`OpDef::read_with`], but `->` and `<=` can stand for `→` and `≤`, as in model files. A system file has only one form.
    pub fn read_ascii(text: &str, known: &Instructions) -> Result<OpDef, ParseReason> {
        OpDef::of_text(text, known.dtypes(), Signs::Both)
    }

    /// The text of the definition with `->` and `<=`, for model files.
    ///
    /// ```
    /// use moonlet::{ops, OpDef};
    ///
    /// let text = "top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over";
    /// let def = OpDef::read_ascii(text, &ops::known()).unwrap();
    /// assert_eq!(def.ascii(), text);
    /// assert_eq!(def.to_string(), "top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over");
    /// ```
    pub fn ascii(&self) -> String {
        // no name can have these signs
        self.to_string().replace('→', "->").replace('≤', "<=")
    }

    pub(crate) fn of_text(text: &str, known: &DTypes, signs: Signs) -> Result<OpDef, ParseReason> {
        read(text, op_def(known, signs)).map_err(|e| ParseReason::NotDefinition { text: text.to_string(), column: e.column, reason: e.reason.into() })
    }

    pub fn name(&self) -> &'static str {
        self.syntax.name
    }

    /// `x` in `sort x{*, over} → …`.
    pub fn operands(&self) -> impl Iterator<Item = &Name> {
        self.operands.iter().map(|o| &o.name)
    }

    pub fn results(&self) -> usize {
        self.results.len()
    }

    /// In the order of the text, first those that name axes: `over`, and then `eps`.
    pub fn attributes(&self) -> impl Iterator<Item = (&'static str, AttrKind)> {
        self.syntax.attrs.iter().map(|a| (a.key, a.kind))
    }

    /// `operand` is counted from 0.
    pub fn has_axis(&self, operand: usize, key: &str) -> bool {
        self.operands.get(operand).is_some_and(|o| o.pattern.axes.iter().any(|v| v.key == key))
    }

    /// Lets code determine the results instead of the rules, for instructions whose rules cannot be written. The text of the
    /// definition does not contain the code, so a file cannot define such an instruction with an `op` line. The element type is
    /// not up to the code: it is that of the definition or of the operands, as for all definitions (SPEC 3.7).
    pub fn with_code(self, code: Code) -> OpDef {
        OpDef { axes: Axes::Code(code), ..self }
    }

    /// Tells tools more. The text of a definition cannot say it, and it does not change what is right.
    pub fn with(self, for_tools: ForTools) -> OpDef {
        OpDef { for_tools, ..self }
    }

    /// The rule for an axis on a line of this instruction: *sum* for `ffn` in `matmul … contract=ffn`. If there is code
    /// ([`OpDef::with_code`]), it can say more than the rule.
    pub fn axis_rule(&self, op: &Op, axis: &Name) -> AxisRule {
        self.rule_of(op.key_of(axis))
    }

    /// That of `*`.
    pub fn rule_of_rest(&self) -> AxisRule {
        self.rule_of(REST)
    }

    /// `key` can be `*`. An axis without a rule is whole.
    pub(crate) fn rule_of(&self, key: &str) -> AxisRule {
        let written = self.clauses.iter().find_map(|c| match c {
            Clause::Rule(r, k) if *k == key => Some(*r),
            _ => None,
        });
        written.unwrap_or(if key == REST { AxisRule::Keep } else { AxisRule::Whole })
    }

    /// A `linear` result needs finite numbers: ∞ · 2 + ∞ · −1 is NaN, and ∞ · (2 − 1) is not.
    pub fn takes(&self, n: Decimal) -> bool {
        n.get().is_finite() || self.linear().next().is_none()
    }

    /// The operands, counted from 0, that can be partial sums together, one list for each `linear`. The result is one too then.
    ///
    /// ```
    /// let def: moonlet::OpDef = "scaled x{*}, y{*}, by{*} → {*} linear (x, y), linear by".parse().unwrap();
    /// assert_eq!(def.linear().collect::<Vec<_>>(), [vec![0, 1], vec![2]]);
    /// ```
    pub fn linear(&self) -> impl Iterator<Item = Vec<usize>> {
        self.clauses.iter().filter_map(|c| if let Clause::Linear(together) = c { Some(together) } else { None }).map(|together| {
            self.operands().enumerate().filter(|(_, o)| together.contains(&o.as_str())).map(|(k, _)| k).collect()
        })
    }

    /// `k` for `over` in `k ≤ over`.
    pub(crate) fn replaced(&self, old: &str) -> Option<&'static str> {
        self.clauses.iter().find_map(|c| match c {
            Clause::Replaces { new, old: o } if *o == old => Some(*new),
            _ => None,
        })
    }

    /// `numbers` are the attributes that are no axes, with their kinds.
    pub(crate) fn build(name: &'static str, operands: Vec<Slot>, numbers: Vec<(&'static str, AttrKind)>, results: Vec<(Pattern, Option<Elem>)>, clauses: Vec<Clause>) -> Result<OpDef, DefinitionError> {
        let (results, stored): (Vec<_>, Vec<_>) = results.into_iter().unzip();
        let (vars, new) = axes_of(&operands, &results)?;
        let keys: Vec<_> = vars.iter().chain(&new).map(|v| v.key).chain(numbers.iter().map(|n| n.0)).collect();
        if let Some(k) = keys.iter().enumerate().find(|(i, k)| keys[..*i].contains(k)).map(|(_, k)| k) {
            return Err(DefinitionError::contradiction(k, format!("`{k}` is the name of two attributes")));
        }
        if let Some((_, o)) = operands.iter().enumerate().find(|(i, o)| operands[..*i].iter().any(|p| p.name == o.name)) {
            return Err(DefinitionError::contradiction(o.name.as_str(), format!("`{}` is the name of two operands", o.name)));
        }
        let kind = |v: &Var| if v.many { AttrKind::Axes } else { AttrKind::Axis };
        let attrs = vars.iter().map(|v| (v.key, kind(v))).chain(new.iter().map(|v| (v.key, AttrKind::NewAxis))).chain(numbers.iter().copied());
        let syntax = Syntax::values(name, operands.len()).results(results.len());
        let def = OpDef {
            syntax: attrs.fold(syntax, |s, (key, kind)| s.attr(key, kind)),
            operands,
            results,
            stored,
            clauses,
            axes: Axes::Rules,
            also: None,
            elems: Elems::Computed,
            for_tools: ForTools::default(),
            broken: (Rule::OP1, Rule::OP2),
        };
        def.consistent(&vars, &new)?;
        Ok(def)
    }

    fn consistent(&self, vars: &[Var], new: &[Var]) -> Result<(), DefinitionError> {
        for (i, c) in self.clauses.iter().enumerate() {
            let of = |c: &Clause| match c {
                Clause::Rule(_, key) => Some(*key),
                Clause::Replaces { new, .. } => Some(*new),
                Clause::Linear(_) => None,
            };
            if let Some(key) = of(c).filter(|key| self.clauses[..i].iter().any(|d| of(d) == Some(*key))) {
                return Err(DefinitionError::contradiction(key, format!("`{key}` has two rules")));
            }
            self.clause_fits(i, vars, new)?;
        }
        if let Some(v) = new.iter().find(|v| v.many || !self.clauses.iter().any(|c| matches!(c, Clause::Replaces { new, .. } if *new == v.key))) {
            return Err(DefinitionError::contradiction(v.key, format!("no operand has the axis `{}`; a new axis needs `{} ≤ <axis of an operand>`", v.key, v.key)));
        }
        self.results_fit(vars)
    }

    /// The clause with the number `i`, by itself and beside those before it.
    fn clause_fits(&self, i: usize, vars: &[Var], new: &[Var]) -> Result<(), DefinitionError> {
        let c = &self.clauses[i];
        match c {
            Clause::Rule(_, key) if *key == REST && self.has_rest() || vars.iter().any(|v| v.key == *key) => {}
            Clause::Rule(_, key) => return Err(DefinitionError::contradiction(key, format!("no operand has the axis `{key}`"))),
            Clause::Replaces { new: k, old } => {
                if new.iter().all(|v| v.key != *k) {
                    return Err(DefinitionError::contradiction(k, format!("`{k}` must be an axis that only results have")));
                }
                if !vars.iter().any(|v| v.key == *old && !v.many) || self.rule_of(old) != AxisRule::Whole {
                    return Err(DefinitionError::contradiction(old, format!("`{old}`, whose place `{k}` takes, must be one axis of an operand, and `whole`")));
                }
                if self.replaced(old) != Some(*k) || self.results.iter().any(|r| r.has(k) && r.has(old)) {
                    return Err(DefinitionError::contradiction(old, format!("only one axis can take the place of `{old}`")));
                }
            }
            Clause::Linear(together) => {
                if let Some(x) = together.iter().find(|x| self.operands().all(|o| o.as_str() != **x)) {
                    return Err(DefinitionError::contradiction(x, format!("there is no operand `{x}` that it could be linear in")));
                }
                if let Some((_, x)) = together.iter().enumerate().find(|(k, x)| together[..*k].contains(x)) {
                    return Err(DefinitionError::contradiction(x, format!("`{x}` appears twice in `{c}`")));
                }
                let same = |d: &Clause| matches!(d, Clause::Linear(all) if all.len() == together.len() && all.iter().all(|x| together.contains(x)));
                if self.clauses[..i].iter().any(same) {
                    return Err(DefinitionError::contradiction(together[0], format!("`{c}` is there twice")));
                }
            }
        }
        Ok(())
    }

    /// Whether an operand has `*`.
    fn has_rest(&self) -> bool {
        self.operands.iter().any(|o| o.pattern.rest)
    }

    /// Every result has the axes that are kept, and none of those that are summed away.
    fn results_fit(&self, vars: &[Var]) -> Result<(), DefinitionError> {
        for key in vars.iter().map(|v| v.key).chain([REST]) {
            let has = |r: &Pattern| r.has(key);
            match self.rule_of(key) {
                _ if key == REST && !self.has_rest() => {
                    if self.results.iter().any(has) {
                        return Err(DefinitionError::contradiction(REST, "a result has `*`, but no operand has".to_string()));
                    }
                }
                AxisRule::Keep if !self.results.iter().all(has) => return Err(DefinitionError::contradiction(key, format!("`{key}` is kept, so every result must have it"))),
                AxisRule::Sum if self.results.iter().any(has) => return Err(DefinitionError::contradiction(key, format!("`{key}` is summed away, so no result can have it"))),
                _ => {}
            }
        }
        Ok(())
    }
}

/// Those of the operands, and those that only results have.
fn axes_of(operands: &[Slot], results: &[Pattern]) -> Result<(Vec<Var>, Vec<Var>), DefinitionError> {
    let mut vars: Vec<Var> = vec![];
    let mut new: Vec<Var> = vec![];
    for (p, input) in operands.iter().map(|o| (&o.pattern, true)).chain(results.iter().map(|r| (r, false))) {
        for (i, v) in p.axes.iter().enumerate() {
            if p.axes[..i].iter().any(|w| w.key == v.key) {
                return Err(DefinitionError::contradiction(v.key, format!("`{}` appears twice in one value", v.key)));
            }
            match vars.iter().chain(&new).find(|w| w.key == v.key) {
                Some(w) if w.many != v.many => return Err(DefinitionError::contradiction(v.key, format!("`{}` must be written with `...` everywhere or nowhere", v.key))),
                Some(_) => {}
                None if input => vars.push(*v),
                None => new.push(*v),
            }
        }
    }
    Ok((vars, new))
}

/// Compares what the text says, and whether there is code, but not what the code does. A further condition is not compared: a file
/// that repeats the definition gets the one with the condition.
impl PartialEq for OpDef {
    fn eq(&self, o: &OpDef) -> bool {
        let text = |d: &OpDef| (d.elems, std::mem::discriminant(&d.axes));
        text(self) == text(o) && (&self.syntax, &self.operands, &self.results, &self.stored, &self.clauses) == (&o.syntax, &o.operands, &o.results, &o.stored, &o.clauses)
    }
}

impl Eq for OpDef {}

impl Instruction for OpDef {
    fn syntax(&self) -> &Syntax {
        &self.syntax
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Compute
    }

    fn expected_result(&self, op: &Op, inputs: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        self.also.iter().for_each(|also| also(op, inputs, t));
        // if the definition gives the element type of every result, the operands need not have the same one
        let elem = if self.stored.iter().all(Option::is_some) { Stored::Any } else { self.elems.stored(op, inputs, t) };
        let elem = |k: usize| self.stored.get(k).cloned().flatten().map_or_else(|| elem.clone(), Stored::As);
        let mut expected = match self.axes {
            Axes::Rules => self.infer(op, inputs, t),
            Axes::Regroup => op.regroup_axes(inputs, self.broken.0, t),
            Axes::Code(code) => code(op, inputs, t),
        };
        if let Some(Expected::Exact(s) | Expected::Pad { state: s, .. } | Expected::Regrouped { state: s, .. }) = &mut expected {
            s.elem = elem(0);
        }
        t.more.iter_mut().enumerate().for_each(|(k, s)| s.elem = elem(k + 1));
        expected
    }

    fn result_rule(&self) -> Rule {
        self.broken.1
    }

    fn for_tools(&self) -> ForTools {
        self.for_tools
    }

    fn definition(&self) -> Option<&OpDef> {
        Some(self)
    }
}

impl std::str::FromStr for OpDef {
    type Err = ParseReason;
    /// Reads the text after `op `. Reading is strict, so the text prints back unchanged. Knows the default table, [`known`].
    fn from_str(s: &str) -> Result<OpDef, ParseReason> {
        OpDef::read_with(s, &known())
    }
}

/// The text of an `op` line without the word `op`.
impl fmt::Display for OpDef {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} ", self.syntax.name)?;
        for (i, o) in self.operands.iter().enumerate() {
            write!(f, "{}{}{}", if i > 0 { ", " } else { "" }, o.name, o.pattern)?;
        }
        for a in &self.syntax.attrs {
            match a.kind {
                AttrKind::Number => write!(f, "{}number", a.text)?,
                AttrKind::Decimal => write!(f, "{}decimal", a.text)?,
                _ => {}
            }
        }
        f.write_str(" → ")?;
        for (i, (r, elem)) in self.results.iter().zip(&self.stored).enumerate() {
            write!(f, "{}{r}", if i > 0 { ", " } else { "" })?;
            elem.iter().try_for_each(|e| write!(f, " {e}"))?;
        }
        if !self.clauses.is_empty() {
            f.write_str(" ")?;
        }
        crate::print::list(f, &self.clauses, ", ")
    }
}

impl fmt::Debug for OpDef {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "OpDef({self})")
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let axes = self.axes.iter().map(|v| format!("{}{}", v.key, if v.many { "..." } else { "" }));
        write!(f, "{{{}}}", self.rest.then(|| REST.to_string()).into_iter().chain(axes).collect::<Vec<_>>().join(", "))
    }
}

impl fmt::Display for AxisRule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            AxisRule::Keep => "keep",
            AxisRule::Sum => "sum",
            AxisRule::Whole => "whole",
        })
    }
}

impl fmt::Display for Clause {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Clause::Rule(r, key) => write!(f, "{r} {key}"),
            Clause::Replaces { new, old } => write!(f, "{new} ≤ {old}"),
            Clause::Linear(together) => match &together[..] {
                [one] => write!(f, "linear {one}"),
                all => write!(f, "linear ({})", all.join(", ")),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn def(text: &str) -> OpDef {
        text.parse().unwrap()
    }

    #[test]
    fn what_the_text_cannot_say_is_added() {
        let plain = def("halve x{*, over} → {*, over} whole over");
        assert_eq!(plain.for_tools(), ForTools::default());
        let told = ForTools { muls: crate::ops::Muls::PerCellRead, ..ForTools::default() };
        let more = plain.clone().with(told);
        // a file that repeats the line has the same instruction
        assert_eq!((more.for_tools(), more == plain), (told, true));
    }

    #[test]
    fn each_new_axis_takes_the_place_of_its_own() {
        let d = def("shrink x{*, a, b} → {*, k, j} whole a, whole b, k ≤ a, j ≤ b");
        assert_eq!([d.replaced("a"), d.replaced("b"), d.replaced("k")], [Some("k"), Some("j"), None]);
        assert_eq!(format!("{d:?}"), format!("OpDef({d})"));
    }

    #[test]
    fn one_operand_with_other_axes_is_enough() {
        let d = def("pick x{*, over}, at{over} → {*, over} whole over");
        assert_eq!((d.operands[0].pattern.rest, d.operands[1].pattern.rest), (true, false));
    }

    #[test]
    fn what_a_call_has_to_say() {
        let d = def("pick x{*, over}, at{over} n=number → {*, k} whole over, k ≤ over");
        assert_eq!(d.operands().map(|n| n.as_str()).collect::<Vec<_>>(), ["x", "at"]);
        assert_eq!(d.attributes().collect::<Vec<_>>(), [("over", AttrKind::Axis), ("k", AttrKind::NewAxis), ("n", AttrKind::Number)]);
        let e = def("pick x{*, over}, at{*} → {*} whole over");
        assert_eq!([e.has_axis(0, "over"), e.has_axis(1, "over"), e.has_axis(0, "*"), e.has_axis(2, "over")], [true, false, false, false]);
    }

    /// Both signs, also mixed. The definition is the same, and prints in one form.
    #[test_case("top x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over"; "ascii")]
    #[test_case("top x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over"; "as in a system file")]
    #[test_case("top x{*, over} -> {*, k}, {*, k} i32 whole over, k ≤ over"; "mixed")]
    fn a_model_file_can_write_both_signs(text: &str) {
        let want = def("top x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over");
        let found = OpDef::read_ascii(text, &known()).unwrap();
        assert_eq!((&found, found.to_string()), (&want, want.to_string()));
    }

    /// The new axis can have the name of an element type.
    #[test]
    fn a_rule_is_not_an_element_type() {
        let d = OpDef::read_ascii("top x{*, over} -> {*, f32} f32 <= over, whole over", &known()).unwrap();
        assert_eq!((d.replaced("over"), &d.stored[..]), (Some("f32"), &[None][..]));
    }

    #[test_case("sort x{*, over} -> {*, over} whole over", "expected the name of a number, found `-> "; "the arrow")]
    #[test_case("top x{*, over} → {*, k} whole over, k <= over", "expected `keep`, `sum` or `whole` and an axis, `<new axis> ≤ <axis>`"; "at most")]
    fn a_system_file_has_one_form(text: &str, says: &str) {
        let e = text.parse::<OpDef>().unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }

    #[test_case("sort x{*, over} - {*, over}", "expected ` -> `, found ` - {"; "half an arrow")]
    #[test_case("sort x{*, over} => {*, over}", "expected the name of a number, found `=> "; "another arrow")]
    #[test_case("top x{*, over} -> {*, k} whole over, k < over", "`<new axis> <= <axis>`"; "less")]
    fn mistakes_in_a_model_file_show_its_signs(text: &str, says: &str) {
        let e = OpDef::read_ascii(text, &known()).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }

    #[test_case("blend a{*}, b{*} → {*} linear c", "there is no operand `c`"; "an operand that is not there")]
    #[test_case("blend a{*, over}, b{*} → {*} sum over, linear over", "there is no operand `over`"; "an axis")]
    #[test_case("blend a{*}, b{*} → {*} linear (a, a)", "`a` appears twice in `linear (a, a)`"; "an operand twice")]
    #[test_case("blend a{*}, b{*} → {*} linear (a, b), linear (b, a)", "`linear (b, a)` is there twice"; "the same operands twice")]
    #[test_case("blend a{*}, b{*} → {*} linear (a)", "without parentheses"; "one operand in parentheses")]
    #[test_case("blend a{*}, b{*} → {*} linear", "after `linear`"; "nothing")]
    fn what_cannot_be_linear(text: &str, says: &str) {
        let e = text.parse::<OpDef>().unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }

    #[test_case("top x{*, over...} → {*, k} whole over, k ≤ over", "must be one axis of an operand"; "several axes")]
    #[test_case("top x{*, over} → {*, k} whole over, k ≤ other", "must be one axis of an operand"; "an axis that is not there")]
    #[test_case("top x{*, over} → {*, k, over} whole over, k ≤ over", "only one axis can take the place"; "one that is still there")]
    #[test_case("top x{*, over} → {*, k, j} whole over, k ≤ over, j ≤ over", "only one axis can take the place"; "one that is replaced already")]
    fn a_new_axis_cannot_take_the_place_of(text: &str, says: &str) {
        let e = text.parse::<OpDef>().unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }
}
