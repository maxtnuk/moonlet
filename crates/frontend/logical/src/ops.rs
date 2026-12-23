//! What a logical file can call by name: some standard instructions of the IR, and those that the file defines with `op` lines.
//!
//! What an operation takes and gives is asked of its definition ([`OpDef`]), which the verifier and the compiler use too. Here is
//! only what a definition does not say: which ones can be called without a line, and a number that a call can leave out. The basic
//! computations (`*`, `*[…]`, `+`, `rename`, lookup and update) are grammar, not operations.

use moonlet::ops::{AttrKind, Instructions};
use moonlet::verify::{transfer, Expected, Rule, State};
use moonlet::{Attr, Decimal, Name, Op, OpDef, Operand, OperandAxis, Type, ValueName};
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

/// The standard instructions that a file can call. The others are what the compiler writes for the grammar, or makes itself.
const CALLED: [&str; 12] = ["amax", "cos", "exp", "maximum", "minimum", "rmsnorm", "rotate_half", "silu", "sin", "softmax", "sqrt", "sum"];

/// Those that it writes with a sign, or as `maximum(x, 0)` and `minimum(x, 0)`, and that are an [`Op`](crate::flat::Compute::Op) in the flat form.
const WRITTEN: [&str; 6] = ["sub", "div", "scale", "offset", "clamp_min", "clamp_max"];

/// Those that [`Flat::without_conditions`](crate::Flat::without_conditions) writes.
const FILLS: [&str; 2] = ["causal_inf", "causal_zero"];

static STANDARD: LazyLock<BTreeMap<&str, Arc<OpDef>>> = LazyLock::new(|| definitions(CALLED));
static CAUSAL: LazyLock<BTreeMap<&str, Arc<OpDef>>> = LazyLock::new(|| definitions(FILLS));
static SIGNS: LazyLock<BTreeMap<&str, Arc<OpDef>>> = LazyLock::new(|| definitions(WRITTEN));

fn definitions<const N: usize>(names: [&'static str; N]) -> BTreeMap<&'static str, Arc<OpDef>> {
    let all = Instructions::standard();
    let def = |name| all.find(name).and_then(|d| d.definition().cloned()).expect("a standard instruction with a definition");
    names.into_iter().map(|name| (name, Arc::new(def(name)))).collect()
}

/// The definitions of the standard instructions that a file does not write with their name.
pub(crate) fn signs() -> &'static BTreeMap<&'static str, Arc<OpDef>> {
    &SIGNS
}

/// The definitions of the standard instructions that fill the cells which a condition leaves out, by name.
pub(crate) fn causal() -> &'static BTreeMap<&'static str, Arc<OpDef>> {
    &CAUSAL
}

/// The definitions of operations that are often needed and are not standard, for help: a file that calls one has to have its line.
pub const LINES: [&str; 2] = ["sort x{*, over} -> {*, over} whole over", "top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over"];

/// Those that every file can call, by name.
pub fn standard() -> &'static BTreeMap<&'static str, Arc<OpDef>> {
    &STANDARD
}

/// The definition of an operation of [`LINES`], as an `op` line has it.
pub fn line(name: &str) -> Option<&'static str> {
    LINES.into_iter().find(|l| l.split(' ').next() == Some(name))
}

/// The number that is meant if a call does not say it.
pub fn usual(op: &str, key: &str) -> Option<Decimal> {
    ((op, key) == ("rmsnorm", "eps")).then(|| Decimal::new(1e-5).expect("a number above 0"))
}

/// How to call it: `softmax(x, over=<axis>)`. What is in brackets can be left out, and is this then.
pub fn usage(def: &OpDef) -> String {
    let mut s = format!("{}({}", def.name(), def.operands().map(|n| n.as_str()).collect::<Vec<_>>().join(", "));
    for (key, kind) in def.attributes() {
        s += &match (kind, usual(def.name(), key)) {
            (_, Some(n)) => format!("[, {key}={n}]"),
            (AttrKind::NewAxis, _) => format!(", {key}=<new axis>:<size>"),
            (AttrKind::Number, _) => format!(", {key}=<whole number>"),
            (AttrKind::Decimal, _) => format!(", {key}=<number>"),
            _ => format!(", {key}=<axis>"),
        };
    }
    s + ")"
}

/// What the results are for values of these types, with `attrs` in the order of the definition. If a rule is broken, which
/// one, and what to say.
///
/// ```
/// use moonlet::{ops::known, Attr, Name, OpDef, Type};
/// use std::sync::Arc;
///
/// let def = Arc::new(OpDef::read_ascii("total x{*, over} -> {*} sum over", &known()).unwrap());
/// let x: Type = "{tok:8, hidden:4} f32 ^".parse().unwrap();
/// let made = moonlet_logical::ops::results(&def, &[x], vec![Attr::Axis(Name::new("hidden").unwrap())]).unwrap();
/// assert_eq!(made[0].axes[0].to_string(), "tok:8");
/// ```
pub fn results(def: &Arc<OpDef>, types: &[Type], attrs: Vec<Attr>) -> Result<Vec<State>, (Option<Rule>, String)> {
    let operand = |(name, t): (&Name, &Type)| Operand {
        value: ValueName { base: name.clone(), layer: None, suffix: vec![] },
        axes: t.axes.iter().map(|a| OperandAxis { name: a.name.clone(), split: vec![] }).collect(),
    };
    let op = Op::of(def.clone().into(), def.operands().zip(types).map(operand).collect(), attrs).map_err(|e| (None, e.to_string()))?;
    let done = transfer(&op, &types.iter().collect::<Vec<_>>());
    if let Some(r) = done.broken.into_iter().next() {
        return Err((Some(r.rule), format!("{}: {}", def.name(), r.detail)));
    }
    let Some(Expected::Exact(first)) = done.expected else {
        return Err((None, format!("the definition of {} does not say what its result is", def.name())));
    };
    Ok([first].into_iter().chain(done.more).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn def(text: &str) -> OpDef {
        OpDef::read_ascii(text, &moonlet::ops::known()).unwrap()
    }

    #[test_case("silu x{*} -> {*}" => "silu(x)"; "nothing to say")]
    #[test_case("rmsnorm x{*, over} eps=decimal -> {*, over} whole over" => "rmsnorm(x, over=<axis>[, eps=1e-5])"; "a number that can be left out")]
    #[test_case("clip x{*} eps=decimal n=number -> {*}" => "clip(x, eps=<number>, n=<whole number>)"; "numbers")]
    #[test_case("top_k x{*, over} -> {*, k}, {*, k} i32 whole over, k <= over" => "top_k(x, over=<axis>, k=<new axis>:<size>)"; "a new axis")]
    #[test_case("where3 c{*}, a{*}, b{*} -> {*}" => "where3(c, a, b)"; "several values")]
    fn how_to_call_it(text: &str) -> String {
        usage(&def(text))
    }

    /// What the help says to write can be read.
    #[test]
    fn the_lines_are_definitions() {
        for l in LINES {
            assert_eq!(def(l).ascii(), l);
            assert_eq!(line(def(l).name()), Some(l));
        }
        assert_eq!((line("silu"), line("sor")), (None, None));
    }
}
