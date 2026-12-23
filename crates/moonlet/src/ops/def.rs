//! What a definition consists of, and its text.

use super::{known, rules, Attr, AttrKind, Computation, Fate, InParts, Instruction, Instructions, Kind, Muls, Op, Syntax, REST};
use crate::types::{Name, ReduceGroup, Type};
use crate::dtype::{DTypes, Elem};
use crate::error::{DefinitionError, ParseReason};
use crate::parse::{op_def, read, Signs};
use crate::rule::Rule;
use crate::verify::{Expected, Stored, Transfer};
use std::fmt;

/// The definition of a compute instruction in one line of text. The [module](super) explains it.
#[derive(Clone)]
pub struct OpDef {
    pub(crate) syntax: Syntax,
    pub(crate) operands: Vec<Slot>,
    /// At least one.
    pub(crate) results: Vec<Pattern>,
    /// The element type that the text gives each result. Where it gives none, [`Elems`] decides.
    pub(crate) stored: Vec<Option<Elem>>,
    pub(crate) clauses: Vec<Clause>,
    /// Takes the place of the rules when the result is determined.
    pub(crate) code: Option<Code>,
    /// What the inputs must also be, besides the rules.
    pub(crate) also: Option<fn(&Op, &[&Type], &mut Transfer)>,
    pub(crate) fate: Option<fn(&Op, usize, &Name) -> Fate>,
    pub(crate) partial: PartialInputs,
    pub(crate) elems: Elems,
    pub(crate) parts: Option<InParts>,
    pub(crate) muls: Muls,
    pub(crate) exact: bool,
    pub(crate) cells_of: Option<usize>,
    /// The rules of SPEC to report: for the inputs, and for the results.
    pub(crate) broken: (Rule, Rule),
}

/// Determines the result from the types of the inputs, as they are on the lines that make them. Reports what is wrong with
/// [`Transfer::bad`]; `None` if no result can be stated. Results after the first go to [`Transfer::more`].
pub type Code = fn(&Op, &[&Type], &mut Transfer) -> Option<Expected>;

/// What happens to an axis that is split over devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisRule {
    /// Every piece is computed alone, and the result is split the same way.
    Keep,
    /// The axis is summed away: the results of the devices are partial sums.
    Sum,
    /// The axis must be neither split nor padded.
    Whole,
}

/// What is done with inputs that are partial sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartialInputs {
    Refused,
    /// Linear in each of two inputs.
    Multiplied,
    /// Linear in two inputs together.
    Added,
}

/// The element type of the results (SPEC 3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Elems {
    /// The one of all operands that can be added. If there are none, the line says it.
    Computed,
    /// The same, for the operands before this one. Those from there on hold only numbers of rows.
    Before(usize),
    /// The one of the only operand. Nothing is computed.
    Kept,
    /// The same, but the axis along which cells share a scale can be another one.
    Regrouped,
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
            Attr::Group(ReduceGroup::Level(_)) if self == AttrKind::Level => AttrKind::Level,
            Attr::Group(_) => AttrKind::LevelOrStage,
            Attr::Order(_) => AttrKind::Order,
            Attr::ReduceOp(_) => AttrKind::ReduceOp,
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

    /// The instruction name.
    pub fn name(&self) -> &'static str {
        self.syntax.name
    }

    /// The names of the operands: `x` in `sort x{*, over} → …`.
    pub fn operands(&self) -> impl Iterator<Item = &Name> {
        self.operands.iter().map(|o| &o.name)
    }

    /// How many results it has.
    pub fn results(&self) -> usize {
        self.results.len()
    }

    /// The attributes in the order of the text, first those that name axes: `over`, and then `eps`.
    pub fn attributes(&self) -> impl Iterator<Item = (&'static str, AttrKind)> {
        self.syntax.attrs.iter().map(|a| (a.key, a.kind))
    }

    /// Whether an operand (counted from 0) must have the axis that this attribute names.
    pub fn has_axis(&self, operand: usize, key: &str) -> bool {
        self.operands.get(operand).is_some_and(|o| o.pattern.axes.iter().any(|v| v.key == key))
    }

    /// Lets code determine the results instead of the rules, for instructions whose rules cannot be written. The text of the
    /// definition does not contain the code, so a file cannot define such an instruction with an `op` line. The element type is
    /// not up to the code: it is that of the definition or of the operands, as for all definitions (SPEC 3.8).
    pub fn with_code(self, code: Code) -> OpDef {
        OpDef { code: Some(code), ..self }
    }

    /// Says what becomes of an axis of an operand (counted from 0), if it does not follow from the rules.
    pub fn with_fate(self, fate: fn(&Op, usize, &Name) -> Fate) -> OpDef {
        OpDef { fate: Some(fate), ..self }
    }

    /// Adds what to do if the axis that must be whole is split. The text of a definition cannot say it.
    pub fn with_parts(self, parts: InParts) -> OpDef {
        OpDef { parts: Some(parts), ..self }
    }

    /// Says how many multiplications there are. Without this they are unknown.
    pub fn with_muls(self, muls: Muls) -> OpDef {
        OpDef { muls, ..self }
    }

    /// Says that no number is rounded ([`Instruction::exact`]). The text of a definition cannot say it.
    pub fn with_exact(self) -> OpDef {
        OpDef { exact: true, ..self }
    }

    /// Says that the cells of the result are those of this operand, counted from 0 ([`Instruction::cells_of`]). The text of a
    /// definition cannot say it.
    pub fn with_cells_of(self, operand: usize) -> OpDef {
        OpDef { cells_of: Some(operand), ..self }
    }

    /// The rule for an axis on a line of this instruction: *sum* for `ffn` in `matmul … contract=ffn`. If there is code
    /// ([`OpDef::with_code`]), it can say more than the rule.
    pub fn axis_rule(&self, op: &Op, axis: &Name) -> AxisRule {
        self.rule_of(op.key_of(axis))
    }

    /// The rule of an axis, given by its attribute or `*`. An axis without a rule is whole.
    pub(crate) fn rule_of(&self, key: &str) -> AxisRule {
        let written = self.clauses.iter().find_map(|c| match c {
            Clause::Rule(r, k) if *k == key => Some(*r),
            _ => None,
        });
        written.unwrap_or(if key == REST { AxisRule::Keep } else { AxisRule::Whole })
    }

    /// The new axis that takes the place of `old`.
    pub(crate) fn replaced(&self, old: &str) -> Option<&'static str> {
        self.clauses.iter().find_map(|c| match c {
            Clause::Replaces { new, old: o } if *o == old => Some(*new),
            _ => None,
        })
    }

    /// `numbers` are the attributes that are no axes, with their kinds. Puts the parts of a definition together. An error if they contradict each other.
    pub(crate) fn build(name: &'static str, operands: Vec<Slot>, numbers: Vec<(&'static str, AttrKind)>, results: Vec<(Pattern, Option<Elem>)>, clauses: Vec<Clause>) -> Result<OpDef, DefinitionError> {
        let (results, stored): (Vec<_>, Vec<_>) = results.into_iter().unzip();
        let mut vars: Vec<Var> = vec![];
        let mut new: Vec<Var> = vec![];
        for (p, input) in operands.iter().map(|o| (&o.pattern, true)).chain(results.iter().map(|r| (r, false))) {
            for (i, v) in p.axes.iter().enumerate() {
                if p.axes[..i].iter().any(|w| w.key == v.key) {
                    return Err(contradiction(v.key, format!("{} appears twice in one value", v.key)));
                }
                match vars.iter().chain(&new).find(|w| w.key == v.key) {
                    Some(w) if w.many != v.many => return Err(contradiction(v.key, format!("{} must be written with ... everywhere or nowhere", v.key))),
                    Some(_) => {}
                    None if input => vars.push(*v),
                    None => new.push(*v),
                }
            }
        }
        let keys: Vec<_> = vars.iter().chain(&new).map(|v| v.key).chain(numbers.iter().map(|n| n.0)).collect();
        if let Some(k) = keys.iter().enumerate().find(|(i, k)| keys[..*i].contains(k)).map(|(_, k)| k) {
            return Err(contradiction(k, format!("{k} is the name of two attributes")));
        }
        if let Some((_, o)) = operands.iter().enumerate().find(|(i, o)| operands[..*i].iter().any(|p| p.name == o.name)) {
            return Err(contradiction(o.name.as_str(), format!("{} is the name of two operands", o.name)));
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
            code: None,
            also: None,
            fate: None,
            parts: None,
            partial: PartialInputs::Refused,
            elems: Elems::Computed,
            muls: Muls::Unknown,
            exact: false,
            cells_of: None,
            broken: (Rule::OP1, Rule::OP2),
        };
        def.consistent(&vars, &new)?;
        Ok(def)
    }

    fn consistent(&self, vars: &[Var], new: &[Var]) -> Result<(), DefinitionError> {
        let rest = self.operands.iter().any(|o| o.pattern.rest);
        for (i, c) in self.clauses.iter().enumerate() {
            let of = |c: &Clause| match c {
                Clause::Rule(_, key) => *key,
                Clause::Replaces { new, .. } => *new,
            };
            if self.clauses[..i].iter().any(|d| of(d) == of(c)) {
                return Err(contradiction(of(c), format!("{} has two rules", of(c))));
            }
            match c {
                Clause::Rule(_, key) if *key == REST && rest || vars.iter().any(|v| v.key == *key) => {}
                Clause::Rule(_, key) => return Err(contradiction(key, format!("no operand has the axis {key}"))),
                Clause::Replaces { new: k, old } => {
                    if new.iter().all(|v| v.key != *k) {
                        return Err(contradiction(k, format!("{k} must be an axis that only results have")));
                    }
                    if !vars.iter().any(|v| v.key == *old && !v.many) || self.rule_of(old) != AxisRule::Whole {
                        return Err(contradiction(old, format!("{old}, whose place {k} takes, must be one axis of an operand, and whole")));
                    }
                    if self.replaced(old) != Some(*k) || self.results.iter().any(|r| r.has(k) && r.has(old)) {
                        return Err(contradiction(old, format!("only one axis can take the place of {old}")));
                    }
                }
            }
        }
        if let Some(v) = new.iter().find(|v| v.many || !self.clauses.iter().any(|c| matches!(c, Clause::Replaces { new, .. } if *new == v.key))) {
            return Err(contradiction(v.key, format!("no operand has the axis {}; a new axis needs '{} ≤ <axis of an operand>'", v.key, v.key)));
        }
        for key in vars.iter().map(|v| v.key).chain([REST]) {
            let has = |r: &Pattern| r.has(key);
            match self.rule_of(key) {
                _ if key == REST && !rest => {
                    if self.results.iter().any(has) {
                        return Err(contradiction(REST, "a result has *, but no operand has".to_string()));
                    }
                }
                AxisRule::Keep if !self.results.iter().all(has) => return Err(contradiction(key, format!("{key} is kept, so every result must have it"))),
                AxisRule::Sum if self.results.iter().any(has) => return Err(contradiction(key, format!("{key} is summed away, so no result can have it"))),
                _ => {}
            }
        }
        Ok(())
    }
}

fn contradiction(key: &str, reason: String) -> DefinitionError {
    DefinitionError::Contradiction { key: key.to_string(), reason }
}

/// Compares what the text says, and whether there is code, but not what the code does. A further condition is not compared: a file
/// that repeats the definition gets the one with the condition.
impl PartialEq for OpDef {
    fn eq(&self, o: &OpDef) -> bool {
        let text = |d: &OpDef| (d.partial, d.elems, d.code.is_some());
        text(self) == text(o) && (&self.syntax, &self.operands, &self.results, &self.stored, &self.clauses) == (&o.syntax, &o.operands, &o.results, &o.stored, &o.clauses)
    }
}

impl Eq for OpDef {}

impl Instruction for OpDef {
    fn syntax(&self) -> &Syntax {
        &self.syntax
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Compute(self)
    }

    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected> {
        self.also.iter().for_each(|also| also(op, inputs, t));
        // what the text says needs no operands that agree
        let elem = if self.stored.iter().all(Option::is_some) { Stored::Any } else { rules::elem(self.elems, op, inputs, t) };
        let elem = |k: usize| self.stored.get(k).cloned().flatten().map_or_else(|| elem.clone(), Stored::As);
        let mut expected = match self.code {
            Some(code) => code(op, inputs, t),
            None => rules::infer(self, op, inputs, t),
        };
        if let Some(Expected::Exact(s) | Expected::Pad { state: s, .. } | Expected::Regrouped { state: s, .. }) = &mut expected {
            s.elem = elem(0);
        }
        t.more.iter_mut().enumerate().for_each(|(k, s)| s.elem = elem(k + 1));
        expected
    }

    fn output_rule(&self) -> Rule {
        self.broken.1
    }

    fn in_parts(&self) -> Option<InParts> {
        self.parts
    }

    fn exact(&self) -> bool {
        self.exact
    }

    fn cells_of(&self) -> Option<usize> {
        self.cells_of
    }

    fn definition(&self) -> Option<&OpDef> {
        Some(self)
    }
}

impl Computation for OpDef {
    fn fate(&self, op: &Op, operand: usize, axis: &Name) -> Fate {
        match self.fate {
            Some(f) => f(op, operand, axis),
            None if self.rule_of(op.key_of(axis)) == AxisRule::Sum => Fate::Summed,
            None => Fate::Stays(axis.clone()),
        }
    }

    fn muls(&self) -> Muls {
        self.muls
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
        assert_eq!((plain.in_parts(), plain.muls()), (None, Muls::Unknown));
        let parts = InParts { sum: "sum", apply: "halve_apply", suffix: "s", zeros: false };
        let more = plain.with_parts(parts).with_muls(Muls::PerCellRead);
        assert_eq!((more.in_parts(), more.muls()), (Some(parts), Muls::PerCellRead));
    }

    #[test]
    fn an_axis_is_summed_only_if_its_rule_says_so() {
        let op: Op = "matmul x[tok, hidden], W[hidden, ffn] contract=hidden".parse().unwrap();
        let name = |n| Name::new(n).unwrap();
        let sum = def("product x{*, contract}, w{*, contract} → {*} sum contract");
        assert_eq!(sum.fate(&op, 0, &name("hidden")), Fate::Summed);
        assert_eq!(sum.fate(&op, 0, &name("tok")), Fate::Stays(name("tok")));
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

    #[test_case("sort x{*, over} -> {*, over} whole over", "expected the name of a number, found '-> "; "the arrow")]
    #[test_case("top x{*, over} → {*, k} whole over, k <= over", "expected keep, sum or whole and an axis, '<new axis> ≤ <axis>'"; "at most")]
    fn a_system_file_has_one_form(text: &str, says: &str) {
        let e = text.parse::<OpDef>().unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }

    #[test_case("sort x{*, over} - {*, over}", "expected ' -> ', found ' - {"; "half an arrow")]
    #[test_case("sort x{*, over} => {*, over}", "expected the name of a number, found '=> "; "another arrow")]
    #[test_case("top x{*, over} -> {*, k} whole over, k < over", "'<new axis> <= <axis>'"; "less")]
    fn mistakes_in_a_model_file_show_its_signs(text: &str, says: &str) {
        let e = OpDef::read_ascii(text, &known()).unwrap_err().to_string();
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
