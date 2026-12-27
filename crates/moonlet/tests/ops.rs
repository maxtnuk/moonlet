//! Definitions of instructions: their text, `op` lines in system files, and what the verifier makes of their rules.

use moonlet::ops::{find, register};
use moonlet::{Attr, Decimal, Name, Op, OpDef, Operand, OperandAxis, System};
use test_case::test_case;

const HEAD: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

";
const SORT: &str = "op sort x{*, over} → {*, over} whole over";
const TOP_K: &str = "op top_k x{*, over} → {*, k}, {*, k} whole over, k ≤ over";

/// A system on two chips. `x` has the given axes, `y` is returned.
fn text(ops: &[&str], x: &str, line: &str) -> String {
    let ops = if ops.is_empty() { String::new() } else { ops.join("\n") + "\n\n" };
    format!("{HEAD}{ops}program\n  chip:ld1: load x ← ext → x : {x}\n  chip:s1: {line}  after(chip:ld1)\n  return y\n")
}

/// Reads and prints a system, and returns what is broken in it, as `RULE (line n): detail`.
fn broken(ops: &[&str], x: &str, line: &str) -> Vec<String> {
    let text = text(ops, x, line);
    let system = System::parse("t.system.moonlet", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(system.to_string(), text);
    system.verify().unwrap().violations.iter().map(|v| v.to_string()).collect()
}

fn unreadable(ops: &[&str], line: &str) -> String {
    System::parse("t.system.moonlet", &text(ops, "{tok:8, hidden:6} f64 ^", line)).unwrap_err().to_string()
}

#[test_case("sort x{*, over} → {*, over} whole over"; "an axis that is not split")]
#[test_case("top_k x{*, over} → {*, k}, {*, k} whole over, k ≤ over"; "two results and a new axis")]
#[test_case("top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over"; "the element type of the second result")]
#[test_case("nearest x{*, over} → {*} i64, {*} whole over"; "the element type of the first result")]
#[test_case("less a{*}, b{*} → {*} i32"; "an element type and no rules")]
#[test_case("f32_axis x{*, over} → {*, f32} whole over, f32 ≤ over"; "an axis with the name of an element type")]
#[test_case("product a{*, contract...}, b{*, contract...} → {*} sum contract"; "several axes under one name")]
#[test_case("nothing_split x{*} → {*} whole *"; "no axis is split")]
#[test_case("clip x{*} low=number high=number → {*}"; "whole numbers")]
#[test_case("leak x{*, over} times=number slope=decimal → {*, over} whole over"; "numbers of both kinds")]
#[test_case("transpose x{a, b} → {b, a} keep a, keep b"; "axes in another order")]
#[test_case("total x{} → {}"; "no axes")]
fn definitions_print_back_unchanged(def: &str) {
    assert_eq!(def.parse::<OpDef>().unwrap().to_string(), def);
}

#[test_case("sort", "expected ` `"; "only a name")]
#[test_case("sort x → {*}", "expected `{`"; "an operand without axes")]
#[test_case("sort x{*,over} → {*}", "expected `, `"; "no space after a comma")]
#[test_case("sort x{*, over} → {*, over} split over", "expected `keep`, `sum` or `whole`"; "an unknown rule")]
#[test_case("sort x{*, over} → {*, over} i23", "unknown element type `i23`; there are "; "an unknown element type at the end")]
#[test_case("sort x{*, over} → {*, over} i23, {*} whole over", "unknown element type `i23`; there are "; "an unknown element type before another result")]
#[test_case("sort x{*, over} → {*, over} i23 whole over", "or the element type of the result, found `i23`"; "an unknown element type before a rule")]
#[test_case("sort x{*, over} → {*, over} f32(over) whole over", "found `(over) whole over`"; "an element type with an axis")]
#[test_case("sort x{*, over} → {*, over} whole over, keep over", "`over` has two rules"; "two rules for an axis")]
#[test_case("sort x{*, over} → {*, over} whole axis", "no operand has the axis `axis`"; "a rule for an unknown axis")]
#[test_case("sort x{*, over} → {*, k} whole over", "no operand has the axis `k`"; "a result with an unknown axis")]
#[test_case("sort x{*, over} → {*, k} keep over, k ≤ over", "and `whole`"; "a shorter axis may not be split")]
#[test_case("sort x{*, over} → {*} keep over", "`over` is kept, so every result must have it"; "a kept axis is not in the result")]
#[test_case("sort x{*, over} → {*, over} sum over", "`over` is summed away"; "a summed axis is in the result")]
#[test_case("sort x{over} → {*, over}", "a result has `*`"; "other axes only in the result")]
#[test_case("sort x{*, over, over} → {*}", "`over` appears twice"; "an axis twice")]
#[test_case("sort x{*, a...}, y{*, a} → {*}", "everywhere or nowhere"; "one axis here and several there")]
#[test_case("sort x{*}, x{*} → {*}", "the name of two operands"; "two operands with one name")]
#[test_case("sort x{*, n} n=number → {*, n}", "the name of two attributes"; "an axis and a number with one name")]
#[test_case("sort x{*} n=number n=decimal → {*}", "the name of two attributes"; "two numbers with one name")]
#[test_case("sort x{*} n=text → {*}", "expected `number` or `decimal`"; "an unknown kind of attribute")]
fn definitions_that_make_no_sense_are_errors(def: &str, why: &str) {
    let e = def.parse::<OpDef>().unwrap_err();
    assert!(e.to_string().contains(why), "{e}");
}

#[test]
fn a_file_brings_its_own_instructions() {
    // the axis that is not sorted can be split
    assert!(broken(&[SORT], "{tok:8/chip, hidden:6} f64", "sort x[tok/chip, hidden] over=hidden → y : {tok:8/chip, hidden:6} f64").is_empty());
    // the lines are counted with those of the definitions
    assert_eq!(
        broken(&[SORT, TOP_K], "{tok:8, hidden:6/chip} f64", "sort x[tok, hidden/chip] over=hidden → y : {tok:8, hidden:6/chip} f64"),
        ["OP1  chip:s1 (line 10): `sort`: axis `hidden` must exist and be neither split nor padded: `{tok:8, hidden:6/chip} f64`"]
    );
    assert_eq!(
        broken(&[SORT], "{tok:8/chip, hidden:6} f64", "sort x[tok/chip, hidden] over=hidden → y : {tok:8, hidden:6} f64 ^"),
        ["OP2  chip:s1 (line 9): `sort` of these inputs gives `{tok:8/chip, hidden:6} f64`, but the line says `{tok:8, hidden:6} f64 ^`\n    help: write `y : {tok:8/chip, hidden:6} f64`"]
    );
}

/// Numbers of both kinds, each in its place, in an instruction that only the file knows.
#[test]
fn a_file_defines_an_instruction_with_numbers() {
    let leak = "op leak x{*} slope=decimal times=number → {*}";
    assert!(broken(&[leak], "{tok:8} f64 ^", "leak x[tok] slope=0.01 times=2 → y : {tok:8} f64 ^").is_empty());
    assert!(unreadable(&[leak], "leak x[tok, hidden] slope=0.01 times=0.5 → y : {tok:8, hidden:6} f64 ^").contains("expected ` → `"));
    assert!(unreadable(&[leak], "leak x[tok, hidden] times=2 → y : {tok:8, hidden:6} f64 ^").contains("missing field `slope=` (before ` times=2"));
    // a file that says something else about an instruction of this table
    assert!(unreadable(&["op rmsnorm x{*, over} → {*, over} whole over"], "silu x[tok] → y : {tok:8} f64 ^").contains("`rmsnorm` already has another definition here"));
}

#[test]
fn instructions_without_a_definition_are_errors() {
    let e = unreadable(&[SORT], "argsort x[tok, hidden] over=hidden → y : {tok:8, hidden:6} f64 ^");
    assert_eq!(e, "t.system.moonlet:9:12: unknown instruction `argsort`; define it with an `op` line in the file, or register it in the program that reads the file (`moonlet::ops::register`)");
    // what a file defines is known only in that file
    assert!(unreadable(&[], "sort x[tok, hidden] over=hidden → y : {tok:8, hidden:6} f64 ^").contains("unknown instruction `sort`;"));
}

#[test_case(&[SORT, SORT], "t.system.moonlet:6: `sort` is defined twice"; "one definition twice")]
#[test_case(&["op silu x{*, over} → {*, over}"], "t.system.moonlet:5: `silu` already has another definition here"; "another definition of a known instruction")]
// the text cannot say what the code of a definition does
#[test_case(&["op lookup table{*, axis}, ids{*} → {*} sum axis"], "with code"; "an instruction with code")]
#[test_case(&["op send x{*} → {*}"], "`send` is not a compute instruction"; "communication")]
#[test_case(&["op sort x{*} → {*} keep"], "t.system.moonlet:5:"; "a definition that cannot be read")]
fn op_lines_that_are_errors(ops: &[&str], why: &str) {
    let e = unreadable(ops, "silu x[tok, hidden] → y : {tok:8, hidden:6} f64 ^");
    assert!(e.contains(why), "{e}");
}

#[test]
fn an_op_line_may_repeat_what_is_known() {
    assert!(broken(&["op silu x{*} → {*}"], "{tok:8} f64 ^", "silu x[tok] → y : {tok:8} f64 ^").is_empty());
}

#[test]
fn several_results() {
    let with = |x: &str, out: &str| broken(&[TOP_K], x, &format!("top_k x[{}] over=expert k=best:2 → {out}", if x.contains("/chip") { "tok/chip, expert" } else { "tok, expert" }));
    assert!(with("{tok:8/chip, expert:6} f64", "y : {tok:8/chip, best:2} f64, i : {tok:8/chip, best:2} f64").is_empty());
    assert!(with("{tok:8, expert:6} f64 ^", "y : {tok:8, best:2} f64 ^, i : {tok:8, best:2} f64 ^").is_empty());
    // each result is checked
    assert_eq!(
        with("{tok:8/chip, expert:6} f64", "y : {tok:8/chip, best:2} f64, i : {tok:8, best:2} f64 ^"),
        ["OP2  chip:s1 (line 9): `top_k` of these inputs gives `{tok:8/chip, best:2} f64` for `i`, but the line says `{tok:8, best:2} f64 ^`\n    help: write `i : {tok:8/chip, best:2} f64`"]
    );
    assert!(with("{tok:8, expert:6} f64 ^", "y : {tok:8, best:2} f64 ^, y : {tok:8, best:2} f64 ^")[0].contains("must have different names"));
    assert!(with("{tok:8, expert:1} f64 ^", "y : {tok:8, best:2} f64 ^, i : {tok:8, best:2} f64 ^")[0].contains("`best:2` must not be longer than `expert:1`"));
    // the number of results is that of the definition
    assert!(unreadable(&[TOP_K], "top_k x[tok, hidden] over=hidden k=best:2 → y : {tok:8, best:2} f64 ^").contains("expected `, `"));
}

#[test]
fn axes_that_are_summed_away_leave_partial_sums() {
    let total = "op total x{*, over} → {*} sum over";
    assert!(broken(&[total], "{tok:8/chip, hidden:6} f64", "total x[tok/chip, hidden] over=hidden → y : {tok:8/chip} f64").is_empty());
    let e = broken(&[total], "{tok:8, hidden:6/chip} f64", "total x[tok, hidden/chip] over=hidden → y : {tok:8} f64 ^");
    assert_eq!(e, ["OP2  chip:s1 (line 9): `total` of these inputs gives `{tok:8} f64 +chip`, but the line says `{tok:8} f64 ^`\n    help: write `y : {tok:8} f64 +chip`"]);
}

/// A convolution, of which no program knows more than the line in the example. Each case divides another axis.
#[test_case("batch:4/chip, ch:4, row:8, col:8", "ch:4, kind:6, up:3, left:3", "batch:4/chip, y:6, z:6, kind:6} f64", None; "each device has some of the images")]
#[test_case("batch:4, ch:4, row:8, col:8", "ch:4, kind:6/chip, up:3, left:3", "batch:4, y:6, z:6, kind:6/chip} f64", None; "each device has some of the filters")]
#[test_case("batch:4, ch:4/chip, row:8, col:8", "ch:4/chip, kind:6, up:3, left:3", "batch:4, y:6, z:6, kind:6} f64 +chip", None; "each device sums up some of the channels")]
#[test_case("batch:4, ch:4/chip, row:8, col:8", "ch:4/chip, kind:6, up:3, left:3", "batch:4, y:6, z:6, kind:6} f64 ^", Some("OP2  chip:c1 (line 10): `conv` of these inputs gives `{batch:4, y:6, z:6, kind:6} f64 +chip`, but the line says"); "without a partial sum")]
#[test_case("batch:4, ch:4, row:8/chip, col:8", "ch:4, kind:6, up:3, left:3", "batch:4, y:6, z:6, kind:6} f64 ^", Some("OP1  chip:c1 (line 10): `conv`: axis `row` must exist and be neither split nor padded: `{batch:4, ch:4, row:8/chip, col:8} f64`"); "cells need their neighbours")]
fn a_convolution(x: &str, f: &str, out: &str, wrong: Option<&str>) {
    let example = include_str!("../../../examples/conv-2-chips.system.moonlet");
    let conv = example.lines().find(|l| l.starts_with("op conv ")).unwrap();
    let load = |id: &str, v: &str, axes: &str| format!("  chip:{id}: load {v} ← ext → {v} : {{{axes}}} f64{}\n", if axes.contains('/') { "" } else { " ^" });
    let read = |axes: &str| axes.split(", ").map(|a| a.split_once(':').unwrap()).map(|(n, s)| n.to_string() + s.trim_start_matches(char::is_numeric)).collect::<Vec<_>>().join(", ");
    let line = format!("  chip:c1: conv x[{}], f[{}] in=ch h=row w=col out=kind a=up b=left oh=y:6 ow=z:6 → r : {{{out}  after(chip:ld1, chip:ld2)\n", read(x), read(f));
    // a partial sum cannot be returned
    let whole = out.replace("+chip", "^");
    let end = if out.ends_with("+chip") { format!("  nvswitch:ar1: all_reduce r group=chip op=sum order=[0 1] → y : {{{whole}  after(chip:c1)\n  return y\n") } else { "  return r\n".to_string() };
    let text = format!("{HEAD}{conv}\n\nprogram\n{}{}{line}{end}", load("ld1", "x", x), load("ld2", "f", f));
    let found = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap().violations;
    assert_eq!(found.len(), wrong.iter().len(), "{found:?}");
    assert!(found.iter().zip(wrong).all(|(f, w)| f.to_string().starts_with(w)), "{found:?}");
}

#[test]
fn axes_without_a_rule_are_whole() {
    let e = broken(&["op sort x{*, over} → {*, over}"], "{tok:8, hidden:6/chip} f64", "sort x[tok, hidden/chip] over=hidden → y : {tok:8, hidden:6/chip} f64");
    assert!(e[0].starts_with("OP1"), "{e:?}");
}

#[test]
fn a_definition_can_be_registered() {
    let def: OpDef = "twice x{*} → {*}".parse().unwrap();
    register(def.clone()).unwrap();
    register(def.clone()).unwrap();
    assert_eq!(find("twice").unwrap().definition(), Some(&def));
    assert!(broken(&[], "{tok:8} f64 ^", "twice x[tok] → y : {tok:8} f64 ^").is_empty());
    assert!(register("twice x{*, a} → {*, a}".parse::<OpDef>().unwrap()).unwrap_err().to_string().contains("already has another definition"));
    assert!(register("silu x{*, a} → {*, a}".parse::<OpDef>().unwrap()).is_err());
}

#[test]
fn operands_and_attributes_must_fit() {
    let x = |axes: &[&str]| Operand { value: "x".parse().unwrap(), axes: axes.iter().map(|a| OperandAxis { name: Name::new(a).unwrap(), split: vec![] }).collect() };
    let over = || Attr::Axis(Name::new("hidden").unwrap());
    assert_eq!(Op::new("softmax", vec![x(&["tok", "hidden"])], vec![over()]).unwrap().to_string(), "softmax x[tok, hidden] over=hidden");
    assert!(Op::new("softmax", vec![], vec![over()]).is_err());
    assert!(Op::new("softmax", vec![x(&["hidden"])], vec![Attr::Number(1)]).is_err());
    let eps = |n| Attr::Decimal(Decimal::new(n).unwrap());
    let mut norm = Op::new("rmsnorm", vec![x(&["hidden"])], vec![over(), eps(1e-6)]).unwrap();
    assert_eq!((norm.to_string().as_str(), norm.decimal("eps")), ("rmsnorm x[hidden] over=hidden eps=1e-6", Ok(1e-6)));
    assert!(norm.set("eps", Attr::Number(1)).is_err() && norm.number("eps").is_err() && norm.decimal("over").is_err());
    norm.set("eps", eps(0.5)).unwrap();
    assert_eq!(norm.decimal("eps"), Ok(0.5));
    assert!(Op::new("rmsnorm", vec![x(&["hidden"])], vec![over()]).is_err());
    assert!(Op::new("unheard_of", vec![], vec![]).is_err());
}
