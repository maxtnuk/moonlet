use super::{after, Fail, list, list0, name, not, refuse, Res, text, Why};
use crate::dtype::{DTypes, Elem};
use crate::ops::{self, AttrKind, AxisRule, Clause, OpDef, Pattern, REST, Slot, Var};
use crate::rule::Rule;
use crate::types::Name;
use winnow::seq;
use winnow::combinator::{alt, delimited, opt, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;

/// `→` and `≤` can be written in two ways.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Signs {
    /// `→` and `≤`: a system file has one form for everything.
    One,
    /// Also `->` and `<=`, which model files use.
    Both,
}

impl Signs {
    /// Whether an arrow begins here, also a wrong one such as ` →` without the space after it. Then the error is about the arrow.
    fn arrow_next(self, i: &str) -> bool {
        i.starts_with(" →") || self == Signs::Both && i.starts_with(" -")
    }

    fn arrow(self, i: &mut &str) -> Res<()> {
        match self {
            Signs::One => text(" → ").void().parse_next(i),
            Signs::Both => alt((" → ", " -> ")).void().context(Why::Text(" -> ")).parse_next(i),
        }
    }

    fn at_most_next(self, i: &str) -> bool {
        i.starts_with(" ≤") || self == Signs::Both && i.starts_with(" <=")
    }

    /// How a message writes it.
    fn at_most(self) -> &'static str {
        if self == Signs::Both { "<=" } else { "≤" }
    }
}

/// `sort x{*, over} → {*, over} whole over`.
pub(crate) fn op_def<'a>(known: &DTypes, signs: Signs) -> impl Parser<&'a str, OpDef, ErrMode<Fail>> {
    move |i: &mut &'a str| definition(known, signs, i)
}

fn definition(known: &DTypes, signs: Signs, i: &mut &str) -> Res<OpDef> {
    let at = *i;
    let key = |what| name(what).map(|n: Name| ops::keep(n.as_str()));
    let (op, _) = (key("the name of an instruction"), text(" ")).parse_next(i)?;
    let operands = list(", ", |i: &mut _| seq!(Slot { name: name("the name of an operand"), pattern: pattern }).parse_next(i)).parse_next(i)?;
    let mut numbers = vec![];
    while !signs.arrow_next(i) {
        let kind = alt(("number".value(AttrKind::Number), "decimal".value(AttrKind::Decimal))).context(Why::Item("`number` or `decimal`"));
        numbers.push((delimited(text(" "), key("the name of a number"), text("=")), kind).parse_next(i)?);
    }
    signs.arrow(i)?;
    let results = list(", ", |i: &mut _| Ok((pattern(i)?, stored(known, signs, i)?))).parse_next(i)?;
    let mut before = None;
    let clauses = after(" ", list(", ", |i: &mut _| {
        let made = clause(signs, before, i)?;
        before = if let Clause::Rule(rule, _) = &made { Some(*rule) } else { None };
        Ok(made)
    })).parse_next(i)?.unwrap_or_default();
    OpDef::build(op, operands, numbers, results, clauses).or_else(|e| refuse(at, Rule::F2, e))
}

fn pattern(i: &mut &str) -> Res<Pattern> {
    let var = |i: &mut _| (name("the name of an axis"), opt("...")).map(|(n, many)| Var { key: ops::keep(n.as_str()), many: many.is_some() }).parse_next(i);
    text("{").parse_next(i)?;
    let rest = opt(REST).parse_next(i)?.is_some();
    if rest && opt("}").parse_next(i)?.is_some() {
        return Ok(Pattern { rest, axes: vec![] });
    }
    if rest {
        text(", ").parse_next(i)?;
        return terminated(list(", ", var), text("}")).map(|axes| Pattern { rest, axes }).parse_next(i);
    }
    list0("}", var).map(|axes| Pattern { rest, axes }).parse_next(i)
}

/// ` i32`, unless a rule or the next result comes.
fn stored(known: &DTypes, signs: Signs, i: &mut &str) -> Res<Option<Elem>> {
    let Some(rest) = i.strip_prefix(' ') else { return Ok(None) };
    let word = &rest[..rest.find(|c| !Name::allows(c)).unwrap_or(rest.len())];
    let next = &rest[word.len()..];
    let Some(dtype) = known.find(word).filter(|_| !signs.at_most_next(next)) else {
        // no rule is only one word
        let alone = next.is_empty() || next.starts_with(", {");
        return if alone && !RULES.contains(&word) { refuse(rest, Rule::DT1, known.unknown(word)) } else { Ok(None) };
    };
    if !dtype.supports_addition() {
        return not(rest, Rule::DT5, format!("what is computed must have an element type whose values can be added, but this result is `{word}`; write another one, and convert the result"));
    }
    *i = next;
    Ok(Some(Elem { dtype, along: None }))
}

/// The words that start a rule of a definition, so no element type can have such a name.
pub(crate) const RULES: [&str; 4] = ["keep", "sum", "whole", "linear"];

/// `whole over`, `sum *`, `k ≤ over`, `linear a` or `linear (a, b)`. `before`: the word of the rule just before it.
fn clause(signs: Signs, before: Option<AxisRule>, i: &mut &str) -> Res<Clause> {
    let at = *i;
    let word = name("a rule").parse_next(i)?;
    let old = match after(" ≤ ", name("the name of an axis")).parse_next(i)? {
        None if signs == Signs::Both => after(" <= ", name("the name of an axis")).parse_next(i)?,
        old => old,
    };
    if let Some(old) = old {
        return Ok(Clause::Replaces { new: ops::keep(word.as_str()), old: ops::keep(old.as_str()) });
    }
    if word.as_str() == "linear" {
        return linear(i);
    }
    let rule = match word.as_str() {
        "keep" => AxisRule::Keep,
        "sum" => AxisRule::Sum,
        "whole" => AxisRule::Whole,
        x if let Some(rule) = before && (i.is_empty() || i.starts_with(',')) => {
            return not(at, Rule::F1, format!("a rule is for one axis, and `{x}` has none; write `{rule} {x}`"));
        }
        x => return not(at, Rule::F1, format!("expected `keep`, `sum` or `whole` and an axis, `<new axis> {} <axis>`, `linear` and an operand, or the element type of the result, found `{x}`", signs.at_most())),
    };
    text(" ").parse_next(i)?;
    alt((REST.value(REST), name("the name of an axis").map(|n| ops::keep(n.as_str())))).map(|key| Clause::Rule(rule, key)).parse_next(i)
}

/// ` a` or ` (a, b)`.
fn linear(i: &mut &str) -> Res<Clause> {
    let at = *i;
    if i.is_empty() || i.starts_with(',') {
        return not(at, Rule::F1, "expected an operand after `linear`, or several in parentheses, such as `(a, b)`".to_string());
    }
    text(" ").parse_next(i)?;
    let operand = |i: &mut _| name("the name of an operand").map(|n: Name| ops::keep(n.as_str())).parse_next(i);
    if opt("(").parse_next(i)?.is_none() {
        return operand(i).map(|one| Clause::Linear(vec![one]));
    }
    let all: Vec<_> = terminated(list(", ", operand), text(")")).parse_next(i)?;
    if let [one] = all[..] {
        return not(at, Rule::F1, format!("write one operand without parentheses: `linear {one}`"));
    }
    Ok(Clause::Linear(all))
}
