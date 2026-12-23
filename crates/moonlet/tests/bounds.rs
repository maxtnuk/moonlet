//! Axes with an upper bound (SPEC 1.6): their text, their rules, and the programs that they stand for.

use moonlet::sizes::Given;
use moonlet::verify::verify_system;
use moonlet::{Instr, Sizes, System};
use test_case::test_case;

fn read(lines: &str) -> System {
    let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n{lines}  return y\n");
    let s = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(s.to_string(), text);
    s
}

/// What `op` breaks which reads x.
fn broken(x: &str, op: &str, y: &str) -> String {
    let s = read(&format!("  chip:ld1: load x ← ext → x : {x}\n  chip:e1: {op} → y : {y}  after(chip:ld1)\n"));
    verify_system(&s).unwrap().violations.iter().map(|v| v.rule.to_string()).collect::<Vec<_>>().join(" ")
}

const X: &str = "{t:..9, h:4} f64 ^";

#[test_case(X, "silu x[t, h]", X => ""; "nothing is split")]
#[test_case(X, "softmax x[t, h] over=t", X => ""; "all entries of it")]
#[test_case(X, "pad x axis=t ..9→×4 value=0", "{t:..9▹×4{0}/chip, h:4} f64" => ""; "padded for the pieces")]
#[test_case(X, "pad x axis=t ..9→×8 value=0", "{t:..9▹×8{0}/(node·chip), h:4} f64" => ""; "two levels")]
#[test_case(X, "pad x axis=t ..9→×8 value=0", "{t:..9▹×8{0}/chip, h:4} f64" => "L3"; "more padding than needed")]
#[test_case(X, "pad x axis=t ..9→×3 value=0", "{t:..9▹×3{0}/chip, h:4} f64" => "L2"; "pieces that are not equal")]
#[test_case(X, "pad x axis=t ..9→×1 value=0", "{t:..9▹×1{0}, h:4} f64 ^" => "N3"; "padding that adds nothing")]
#[test_case(X, "pad x axis=t ..8→×4 value=0", "{t:..8▹×4{0}/chip, h:4} f64" => "PD1 N2"; "another bound")]
#[test_case(X, "pad x axis=t 9→12 value=0", "{t:9▹12{0}/chip, h:4} f64" => "PD1 N2"; "a size in the place of a bound")]
#[test_case("{t:..8/chip, h:4} f64", "silu x[t/chip, h]", "{t:..8/chip, h:4} f64" => "L2 L2"; "split without padding")]
#[test_case(X, "rotate_half x[t, h] axis=t", X => "PM3"; "halves")]
#[test_case(X, "select x[t, h] axis=t index=0", "{h:4} f64 ^" => "SL1"; "one entry")]
#[test_case(X, "unflatten x[t, h] t→a:3,b:3", "{a:3, b:3, h:4} f64 ^" => "UF1"; "taken apart")]
#[test_case(X, "flatten x[t, h] t,h→a", "{a:36} f64 ^" => "FL1"; "put together")]
fn rules(x: &str, op: &str, y: &str) -> String {
    let mut all: Vec<String> = broken(x, op, y).split(' ').map(|s| s.to_string()).collect();
    all.sort_by_key(|r| r != "PD1");
    all.join(" ")
}

/// The formula is that of a size that is known: the smallest multiple.
#[test]
fn every_size_up_to_the_bound() {
    let s = read("  chip:ld1: load x ← ext → x : {t:..9, h:4} f64 ^\n  chip:pd1: pad x axis=t ..9→×4 value=0 → x.pd : {t:..9▹×4{0}/chip, h:4} f64  after(chip:ld1)\n  chip:e1: rename x.pd[t/chip, h] t→s → y : {s:..9▹×4{0}/chip, h:4} f64  after(chip:pd1)\n");
    let lines: Vec<&Instr> = s.program.instrs.iter().map(|p| &p.instr).collect();
    for n in 1..=9usize {
        let given = Given { name: "x".to_string(), ty: &lines[0].out.ty, shape: vec![n, 4] };
        let sizes = Sizes::find(&[given], &lines).unwrap();
        assert_eq!(sizes.to_string(), format!("s={n}, t={n}"));
        let now: Vec<String> = lines.iter().map(|i| sizes.instr(i).unwrap().to_string()).collect();
        let to = n.div_ceil(4) * 4;
        assert!(now[0].ends_with(&format!("x : {{t:{n}, h:4}} f64 ^")), "{}", now[0]);
        assert!(now[1].contains(&format!("axis=t {n}→{to} value=0 → x.pd : {{t:{n}▹{to}{{0}}/chip")), "{}", now[1]);
        assert!(now[2].contains(&format!("y : {{s:{n}▹{to}{{0}}/chip")), "{}", now[2]);
    }
}

#[test_case(&[("x", 10)], "the axis t has 10 entries in x, but the program was compiled for at most 9. Compile it again with a larger bound: dim t:..10"; "too many")]
#[test_case(&[("x", 0)], "the axis t has no entries in x. It needs at least 1"; "none")]
#[test_case(&[("x", 5), ("w", 6)], "the axis t has 5 entries in x and 6 in w. In one run it has one size"; "two inputs differ")]
#[test_case(&[], "nothing says how many entries the axis t has: no input has it"; "no input")]
fn sizes_that_cannot_be(given: &[(&str, usize)], want: &str) {
    let s = read("  chip:ld1: load y ← ext → y : {t:..9} f64 ^\n");
    let line = &s.program.instrs[0].instr;
    let given: Vec<Given> = given.iter().map(|(name, n)| Given { name: name.to_string(), ty: &line.out.ty, shape: vec![*n] }).collect();
    assert_eq!(Sizes::find(&given, &[line]).unwrap_err().to_string(), want);
}

/// Layers in a loop, with an axis that has a bound. The body is checked with it once for all rounds and sizes.
#[test_case("{t:..8▹×4{0}/chip, h:4} f64", "{t:..8▹×4{0}/chip, h:4} f64" => ""; "the same bound")]
#[test_case("{t:..9▹×4{0}/chip, h:4} f64", "{t:..8▹×4{0}/chip, h:4} f64" => "N2 OP2 LP4"; "another bound inside")]
#[test_case("{t:8/chip, h:4} f64", "{t:..8▹×4{0}/chip, h:4} f64" => "N2 OP2 LP4"; "a size inside")]
#[test_case("{t:..8/chip, h:4} f64", "{t:..8▹×4{0}/chip, h:4} f64" => "OP2 L2 LP4"; "no padding inside")]
fn in_a_loop(inside: &str, result: &str) -> String {
    let s = read(&format!(
        "  chip:ld1: load x ← ext → x : {{t:..8, h:4}} f64 ^\n  chip:pd1: pad x axis=t ..8→×4 value=0 → x.pd : {{t:..8▹×4{{0}}/chip, h:4}} f64  after(chip:ld1)\n  \
         chip:lp1: loop l:3 carry a=x.pd → y : {result}  after(chip:pd1)\n    chip:e1@l: silu a[t/chip, h] → b@l : {inside}\n    yield b@l\n"
    ));
    verify_system(&s).unwrap().violations.iter().map(|v| v.rule.to_string()).collect::<Vec<_>>().join(" ")
}
