//! What a logical file can call by name: four standard instructions of the IR, and those that the file defines with `op` lines.
//!
//! What an operation takes and gives is asked of its definition ([`OpDef`]), which the verifier and the compiler use too. Here is
//! only what a definition does not say: which ones can be called without a line, and a number that a call can leave out. The basic
//! computations (`*`, `*[…]`, `+`, `rename`, lookup and update) are grammar, not operations.

use moonlet::ops::{AttrKind, Instructions};
use moonlet::{Decimal, OpDef};
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

/// The standard instructions that a file can call. The others are what the compiler writes for the grammar, or makes itself.
const CALLED: [&str; 4] = ["rmsnorm", "rotate_half", "silu", "softmax"];

static STANDARD: LazyLock<BTreeMap<&str, Arc<OpDef>>> = LazyLock::new(|| {
    let all = Instructions::standard();
    let def = |name| all.find(name).and_then(|d| d.definition().cloned()).expect("a standard instruction with a definition");
    CALLED.into_iter().map(|name| (name, Arc::new(def(name)))).collect()
});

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
