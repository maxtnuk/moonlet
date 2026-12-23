//! Lines inside of a `loop` (SPEC 3.9). The files are those of `corpus/loops`. A case changes their text as it stands, so it also
//! says that the lines around it keep their places.

use super::*;
use test_case::test_case;

/// The text of a file with every `old` replaced, each of which must be there.
fn changed(base: &str, edits: &[(&str, &str)]) -> String {
    let text = common::text(&format!("loops/{base}.system.moonlet"));
    edits.iter().fold(text, |text, (old, new)| {
        assert!(text.contains(old) && old != new, "there is no '{old}' to change");
        text.replacen(old, new, 1)
    })
}

#[test_case("layers"; "layers on two nodes")]
#[test_case("nested"; "a loop inside of a loop, and two values carried")]
fn right(base: &str) {
    let text = common::text(&format!("loops/{base}.system.moonlet"));
    let s = System::parse(base, &text).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), text);
    let r = verify_system(&s).unwrap();
    assert_eq!((r.violations, r.notes), (vec![], vec![]));
}

// ---------------- the rules of loops ----------------

#[test_case("nested", "LP1", &[("loop i:3", "loop chip:3")]; "a loop has the name of a level")]
#[test_case("nested", "LP1", &[("loop j:2", "loop i:2")]; "a loop has the name of the one around it")]
#[test_case("nested", "LP1", &[("loop i:3", "loop i:0")]; "no rounds")]
#[test_case("nested", "LP1", &[("loop i:3", "loop 7:3")]; "the name of a loop is a number")]
#[test_case("layers", "LP2", &[("send r@1 group", "send r@l group")]; "a round is named outside of its loop")]
#[test_case("layers", "LP2", &[("W@l ← ext → W@l", "W@k ← ext → W@k")]; "the round of a loop that is not there")]
#[test_case("layers", "LP2", &[("chip:e1@l:", "chip:e1@k:"), ("chip:e1@l,", "chip:e1@k,")]; "an instruction has the round of a loop that is not there")]
#[test_case("layers", "LP2", &[("yield r@l", "yield r@k")]; "a yielded value has the round of another loop")]
#[test_case("nested", "LP2", &[("add t[", "add s[")]; "a value is read outside of the loop that makes it")]
#[test_case("nested", "LP2", &[("chip:e4: add p[", "chip:e4: add b[")]; "a carried value is read outside of its loop")]
#[test_case("layers", "LP4", &[("carry h@l=x → r@1 : {tok:8, hidden:4}", "carry h@l=x → r@1 : {tok:8, hidden:4/chip}"), ("^ @node:0  after(chip:ld1, chip:ld2)", "^node @node:0  after(chip:ld1, chip:ld2)")]; "the first value is whole and the result is split")]
#[test_case("nested", "LP4", &[("yield b, u", "yield b, x"), ("load x ← ext → x : {tok:4, hidden:4}", "load x ← ext → x : {hidden:4, tok:4}")]; "the axes have another order")]
#[test_case("nested", "LP4", &[("yield b, u", "yield u")]; "fewer values are yielded than carried")]
#[test_case("nested", "LP4", &[("yield s2", "yield s2, c")]; "more values are yielded than carried")]
#[test_case("nested", "LP4", &[("load x ← ext → x : {tok:4, hidden:4} f64", "load x ← ext → x : {tok:4, hidden:4} f32")]; "the first value has another element type")]
#[test_case("layers", "LP5", &[("d@l : {tok:8, hidden:4} f64 ^ @node:0", "d@l : {tok:8, hidden:4} f64 ^")]; "a value is on more devices than the loop")]
#[test_case("layers", "LP5", &[("load c ← ext → c : {hidden:4} f64 ^", "load c ← ext → c : {hidden:4} f64 ^ @node:0"),
    ("    chip:e2@l: add h@l[tok, hidden], d@l[tok, hidden] → r@l : {tok:8, hidden:4} f64 ^ @node:0  after(nvswitch:ar1@l)\n    yield r@l",
     "    ib:sd2@l: send d@l group=node from=0 to=1 → r@l : {tok:8, hidden:4} f64 ^ @node:1  after(nvswitch:ar1@l)\n    yield r@l")]; "a send inside of a loop")]
#[test_case("nested", "LP6", &[("after(chip:e1)", "after(chip:e1, chip:ld2)")]; "a line inside waits for one outside")]
#[test_case("nested", "LP6", &[("after(chip:lp2)", "after(chip:lp2, chip:e1)")]; "a line outside waits for one inside")]
#[test_case("nested", "LP6", &[("after(chip:e1)", "after(chip:e1, prep/chip:e1)")]; "a line inside waits for another program")]
fn breaks_a_rule_of_loops(base: &str, rule: &str, edits: &[(&str, &str)]) {
    found(base, rule, edits);
}

// ---------------- the other rules, inside of a loop and around it ----------------

#[test_case("nested", "F3", &[("chip:e2:", "chip:ld1:")]; "an instruction has the name of one outside")]
#[test_case("nested", "F4", &[("→ s2 :", "→ w :"), ("yield s2", "yield w")]; "a value has the name of one outside")]
#[test_case("nested", "F4", &[("→ s2 :", "→ c :"), ("yield s2", "yield c")]; "a value has the name of a carried one")]
#[test_case("nested", "F4", &[("carry c=a", "carry x=a"), ("mul c[", "mul x[")]; "a carried value has the name of one outside")]
#[test_case("nested", "F5", &[("after(chip:e1)", "after(chip:e1, chip:e9)")]; "after names an instruction that is nowhere")]
#[test_case("nested", "F7", &[("silu s[", "silu z[")]; "nothing makes a value that is read inside")]
#[test_case("nested", "F7", &[("yield s2", "yield z")]; "nothing makes a yielded value")]
#[test_case("nested", "F7", &[("carry a=x", "carry a=z")]; "nothing makes the first value")]
#[test_case("nested", "F8", &[("  after(chip:ld1, chip:ld2)", "  after(chip:ld1)")]; "the loop does not wait for a value that is read two loops deep")]
#[test_case("nested", "F8", &[("  after(chip:e1)", "")]; "a line does not wait for one of the same body")]
#[test_case("nested", "F8", &[("f64 ^  after(chip:lp1)", "f64 ^")]; "what reads a result does not wait for the loop")]
#[test_case("nested", "F8", &[("yield b, u", "yield b, q")]; "a loop yields its own result")]
#[test_case("nested", "N2", &[("load w ← ext → w : {hidden:4}", "load w ← ext → w : {hidden:5}")]; "an axis has another size inside than outside")]
#[test_case("layers", "MM2", &[("d@l.p : {tok:8, hidden:4} f64 ^node +chip", "d@l.p : {tok:8, hidden:4} f64 ^")]; "a rule of an instruction inside")]
#[test_case("layers", "L5", &[("nvswitch:ar1@l", "ib:ar1@l"), ("nvswitch:ar1@l", "ib:ar1@l")]; "a rule about the topology inside")]
#[test_case("layers", "L5", &[("chip:lp1", "ib:lp1"), ("chip:lp1", "ib:lp1")]; "a link does a loop")]
fn breaks_another_rule(base: &str, rule: &str, edits: &[(&str, &str)]) {
    found(base, rule, edits);
}

fn found(base: &str, rule: &str, edits: &[(&str, &str)]) {
    let text = changed(base, edits);
    let s = System::parse(base, &text).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), text);
    let found = verify_system(&s).unwrap().violations;
    assert!(rules(&found).contains(rule), "{rule} is not among the violations:{}", shown(&found));
    // each one says the line that it is about
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    for f in &found {
        let line = lines[f.line - 1];
        let start = f.at.as_ref().map_or("yield ".to_string(), |at| format!("{}:{}: ", at.binary, at.id));
        assert!(line.starts_with(&start), "{f}: {line}");
    }
}

/// Padding that a loop reads or yields could be summed there, so only 0 is sure to be right.
#[test_case("0", None; "zero")]
#[test_case("1", Some("PD4"); "another value")]
fn padding_that_goes_into_a_loop(value: &str, rule: Option<&str>) {
    let ty = format!("{{h:3▹4{{{value}}}/chip}} f64");
    let text = format!(
        "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {{h:3}} f64 ^\n  \
         chip:pd1: pad x axis=h 3→4 value={value} → x.pd : {ty}  after(chip:ld1)\n  chip:lp1: loop l:2 carry a=x.pd → y : {ty}  after(chip:pd1)\n    \
         chip:e1: silu a[h/chip] → b : {ty}\n    yield b\n  return y\n"
    );
    let found = verify_system(&System::parse("pad", &text).unwrap_or_else(|e| panic!("{e}"))).unwrap().violations;
    assert_eq!(rules(&found), rule.map(String::from).into_iter().collect(), "{}", shown(&found));
}

/// A value between two stages of a sum has some shares already added.
#[test]
fn a_loop_does_not_carry_a_value_between_stages() {
    let ty = "{t:3} f64 +chip";
    let text = format!(
        "topology\n  level chip device\n  level node = chip × 4  pcie bw=64\n\nprogram\n  chip:ld1: load x ← ext → x : {ty}\n  \
         chip:lp1: loop l:2 carry a=x → y : {ty}  after(chip:ld1)\n    pcie:ar1: all_reduce a group=chip[{{0 1}}{{2 3}}] op=sum → b : {ty}\n    \
         pcie:ar2: all_reduce b group=chip[{{0 2}}{{1 3}}] op=sum → c : {{t:3}} f64 ^  after(pcie:ar1)\n    yield b\n  return y\n"
    );
    let found = verify_system(&System::parse("stage", &text).unwrap_or_else(|e| panic!("{e}"))).unwrap().violations;
    assert!(rules(&found).contains("AR4"), "{}", shown(&found));
}

// ---------------- reading ----------------

#[test_case(&[("loop l:2..3", "loop l:0..3")], 19, "is written with the number of rounds: l:4"; "a range from 0")]
#[test_case(&[("loop l:2..3", "loop l:3..2")], 19, "must not be below the first"; "a range that ends before it begins")]
#[test_case(&[(" carry h@l=x", "")], 9, "missing field carry"; "nothing is carried")]
#[test_case(&[("    chip:ld1@l", "   chip:ld1@l")], 10, "indented by 4 spaces"; "three spaces")]
#[test_case(&[("    yield r@l\n", "")], 17, "or 'yield <value>' inside of chip:lp1"; "nothing is yielded")]
#[test_case(&[("  ib:sd1@1", "    ib:sd1@1")], 18, "expected a binary name"; "a line after the loop is indented like one inside")]
#[test_case(&[("  return y", "  yield y")], 28, "expected ':'"; "yield in the place of return")]
#[test_case(&[("chip:e1@l: mul", "chip:e0@l: mul"), ("    chip:ld2@l: load V@l ← ext → V@l : {ffn:6/chip, hidden:4} f64 ^node @node:0\n", ""),
    ("    yield r@l", "    chip:ld2@l: load V@l ← ext → V@l : {ffn:6/chip, hidden:4} f64 ^node @node:0\n    yield r@l")], 13, "canonical order has chip:ld2@l"; "a line inside comes before one that it waits for")]
#[test_case(&[("  chip:ld2: load c ← ext → c : {hidden:4} f64 ^\n", ""), ("  return y", "  chip:ld2: load c ← ext → c : {hidden:4} f64 ^\n  return y")], 8, "canonical order has chip:ld2"; "a loop comes before a line that it waits for")]
#[test_case(&[("W@l ← ext", "W@01 ← ext")], 10, "expected a number"; "a layer with a zero before it")]
fn cannot_be_read(edits: &[(&str, &str)], line: usize, why: &str) {
    let e = System::parse("x", &changed("layers", edits)).unwrap_err();
    assert!(e.line == line && e.to_string().contains(why), "{e}");
}

#[test]
fn a_loop_without_lines() {
    let text = common::text("loops/nested.system.moonlet");
    let inside: String = text.lines().filter(|l| l.starts_with("      chip")).map(|l| format!("{l}\n")).collect();
    let e = System::parse("x", &text.replace(&inside, "")).unwrap_err();
    assert_eq!((e.line, e.to_string().contains("there must be an instruction inside of chip:lp2")), (10, true), "{e}");
}

#[test]
fn a_loop_is_not_one_line() {
    let e = "chip:lp1: loop i:3 carry a=x → y : {} f64 ^".parse::<moonlet::Placed>().unwrap_err();
    assert!(e.to_string().contains("only as a part of a file"), "{e}");
}

/// Whatever the order in which a program is built, its text is the canonical one, also inside of a loop.
#[test]
fn printing_sorts_the_lines_inside() {
    let text = common::text("loops/layers.system.moonlet");
    let mut s = System::parse("x", &text).unwrap();
    for b in s.program.instrs.iter_mut().flat_map(|p| &mut p.instr.bodies) {
        b.lines.sort_by(|a, b| a.binary.cmp(&b.binary).reverse());
    }
    assert_eq!(s.to_string(), text);
    let sorted = System::new(s.topology.clone(), s.program.clone(), s.returns.clone());
    assert_eq!(sorted, System::parse("x", &text).unwrap());
}
