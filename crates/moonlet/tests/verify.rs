//! The verifier: every sample of `corpus` gets the verdict of its class, plus rules and corner cases the samples do not cover.

mod common;

use common::{rows, sample, system, valid};
use moonlet::verify::*;
use moonlet::*;
use std::collections::{BTreeMap, BTreeSet};

fn rules(f: &[SystemFinding]) -> BTreeSet<String> {
    f.iter().map(|f| f.rule.to_string()).collect()
}

#[test]
fn valid_has_no_violation() {
    let rows = rows("valid.tsv");
    assert_eq!(rows.len(), 17);
    for r in &rows {
        assert_eq!(verify_system(&valid(&r["name"])).unwrap().violations, [], "{}", r["name"]);
    }
}

/// T and L: the rule is reported as broken. V: nothing is. U: nothing is, but there is a note that the base does not have.
#[test]
fn invalid_falls_in_its_class() {
    let (mut wrong, mut seen, mut unreadable) = (vec![], BTreeMap::new(), vec![]);
    for r in rows("invalid.tsv") {
        let (name, rule, class) = (&r["name"], &r["rule"], &r["class"]);
        *seen.entry(class.clone()).or_insert(0) += 1;
        // the rules of SPEC 3.5 are those that need the topology
        assert_eq!(class == "L", rule.starts_with('L') && rule[1..].parse::<u8>().is_ok(), "{name}");
        let (v, notes) = match sample(&format!("invalid/{name}")) {
            Ok(s) => {
                let got = verify_system(&s).unwrap();
                let base = verify_system(&valid(&r["base"])).unwrap().notes;
                let new: Vec<_> = got.notes.into_iter().filter(|n| base.iter().all(|b| (b.rule, &b.at) != (n.rule, &n.at))).collect();
                (rules(&got.violations), rules(&new))
            }
            Err(e) => {
                unreadable.push(name.clone());
                (BTreeSet::from([e.rule.unwrap().to_string()]), BTreeSet::new())
            }
        };
        let ok = match class.as_str() {
            "T" | "L" => v.contains(rule),
            "V" => v.is_empty(),
            "U" => v.is_empty() && notes.contains(rule),
            _ => panic!("{class}"),
        };
        if !ok {
            wrong.push(format!("{name} ({class} {rule}): {v:?}, notes {notes:?}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(seen, BTreeMap::from([("T".into(), 65), ("L".into(), 9), ("V".into(), 5), ("U".into(), 5)]));
    assert_eq!(unreadable, ["f1-brace", "f1-wait-tail", "f2-op", "ag4-no-order", "ar3-op"]);
}

/// Instructions of `chip` on a node of two chips. The value of the last line is returned.
fn chip(text: &str) -> SystemReport {
    let lines: Vec<_> = text.lines().map(|l| format!("chip:{l}")).collect();
    let last: Placed = lines.last().unwrap().parse().unwrap();
    verify_system(&system(valid("hidden-chip").topology, &lines, &last.instr.out.name.to_string())).unwrap()
}

/// The first inputs come from loads; the last line is the one to look at.
fn hits(text: &str) -> (Vec<String>, Vec<String>) {
    let r = chip(text);
    let code = |f: &[SystemFinding]| f.iter().filter(|f| !matches!(f.rule, Rule::RT1 | Rule::RT2 | Rule::N5 | Rule::LD2)).map(|f| f.rule.to_string()).collect();
    (code(&r.violations), code(&r.notes))
}

/// Rules without a sample in the corpus: the output must equal the input.
#[test]
fn output_must_equal_input() {
    for (rule, line) in [
        ("NM2", "e1: rmsnorm x[tok, hidden] over=hidden → y : {tok:4} ^  after(chip:ld1)"),
        ("NM2", "e1: softmax x[tok, hidden] over=hidden → y : {tok:4, hidden:4/chip}  after(chip:ld1)"),
        ("PM2", "e1: rotate_half x[tok, hidden] axis=hidden → y : {hidden:4, tok:4} ^  after(chip:ld1)"),
        ("RN2", "e1: rename x[tok, hidden] tok→t → y : {t:4/chip, hidden:4}  after(chip:ld1)"),
    ] {
        assert_eq!(hits(&format!("ld1: load x ← ext → x : {{tok:4, hidden:4}} ^\n{line}\n")).0, [rule], "{line}");
    }
    let two = "ld1: load x ← ext → x : {tok:4, h:4/chip}\nld2: load s ← ext → s : {tok:4} ^\n";
    assert_eq!(hits(&format!("{two}e1: rmsnorm_apply x[tok, h/chip], s[tok] over=h n=4 → y : {{tok:4, h:4}} ^  after(chip:ld1, chip:ld2)\n")).0, ["RA2"]);
}

/// SPEC 6.4: multiplying a partial sum, or adding two equal kinds, is not called a violation. What is arithmetically wrong is O3.
#[test]
fn partial_through_linear_ops_is_open() {
    let head = "ld1: load x ← ext → x : {tok:4} +chip\nld2: load w ← ext → w : {tok:4} ^\nld3: load p ← ext → p : {tok:4} +chip\nld4: load s ← ext → s : {tok:4/chip}\n";
    let run = |op: &str, tail: &str| hits(&format!("{head}e1: {op} → y : {{tok:4}} {tail}  after(chip:ld1, chip:ld2, chip:ld3, chip:ld4)\n"));
    let none: Vec<String> = vec![];
    assert_eq!(run("mul x[tok], w[tok]", "+chip"), (none.clone(), vec!["O3".to_string()]));
    assert_eq!(run("add x[tok], p[tok]", "+chip"), (none.clone(), vec!["O3".to_string()]));
    // under neither reading does it become whole
    assert_eq!(run("mul x[tok], w[tok]", "^").0, ["EW2"]);
    assert_eq!(run("add x[tok], w[tok]", "+chip").0, ["O3"]);
    assert_eq!(run("mul x[tok], p[tok]", "+chip").0, ["O3"]);
    assert_eq!(run("mul x[tok], s[tok/chip]", "+chip").0, ["EW1", "O3"]);
    assert_eq!(run("silu x[tok]", "+chip").0, ["O3", "AP1"]);
}

/// SPEC 6.5: the value of padding that is thrown away is undecided; if it is summed, it must be 0.
#[test]
fn pad_value_matters_only_when_summed() {
    let head = "ld1: load x ← ext → x : {tok:4, h:4} ^\nld2: load W ← ext → W : {h2:6, f:2} ^\npd1: pad x axis=h 4→6 value=1 → x.pd : {tok:4, h:4▹6{1}} ^  after(chip:ld1)\n";
    let (v, n) = hits(&format!("{head}tr1: trim x.pd axis=h → y : {{tok:4, h:4}} ^  after(chip:pd1)\n"));
    assert_eq!((v, n), (vec![], vec!["PD4".to_string()]));
    let (v, n) = hits(&format!(
        "{head}e1: rename x.pd[tok, h] h→k → r : {{tok:4, k:4▹6{{1}}}} ^  after(chip:pd1)\ne2: silu r[tok, k] → q : {{tok:4, k:4▹6{{1}}}} ^  after(chip:e1)\nm1: matmul q[tok, k], q[tok, k] contract=k → y : {{tok:4}} ^  after(chip:e2)\n"
    ));
    assert_eq!((v, n), (vec!["PD4".to_string()], vec![]));
}

/// Cutting a whole axis so that one digit splits two axes is N1.
#[test]
fn cutting_twice_by_one_digit() {
    let (v, n) = hits("ld1: load x ← ext → x : {tok:4, h:4/chip}\ne1: silu x[tok/chip, h/chip] → y : {tok:4, h:4/chip}  after(chip:ld1)\n");
    assert_eq!((v, n), (vec!["N1".to_string(), "AP1".to_string()], vec!["LD3".to_string()]));
}

/// Outside the core form the state is only noted, not checked, but the rules on names and the topology still apply.
#[test]
fn forms_outside_spec_are_only_noted() {
    let lines = [
        "chip:ld1: load x ← ext at=chip:0 → x.w : {h:4} @chip:0".to_string(),
        "nvswitch:sc1: scatter x.w group=chip root=0 axis=h order=[0 1] → x : {h:4/chip}  after(chip:ld1)".to_string(),
    ];
    let r = verify_system(&system(valid("hidden-chip").topology, &lines, "x")).unwrap();
    assert_eq!((r.violations, r.notes.iter().filter(|n| n.rule == Rule::Outside).count()), (vec![], 2));
    let (v, n) = hits("ld1: load k ← ext → k : {tok, h:4} ^\ne1: rename k[tok, h] {tok → t:tok ≤ tok} → y : {t, h:4} ^  after(chip:ld1)\n");
    assert_eq!((v, n.iter().all(|r| r == "outside")), (vec![], true));
}

/// The result does not depend on the order in which a program lists its instructions.
#[test]
fn order_of_instructions_does_not_matter() {
    let key = |s: &System| {
        let r = verify_system(s).unwrap();
        let k = |f: &[SystemFinding]| f.iter().map(|f| (f.rule, f.at.clone())).collect::<BTreeSet<_>>();
        (k(&r.violations), k(&r.notes))
    };
    for r in rows("invalid.tsv") {
        // skip rules whose place is by definition the 'second' line, or one point of a cycle
        if ["F3", "F4", "F6", "N2"].contains(&r["rule"].as_str()) {
            continue;
        }
        let Ok(mut s) = sample(&format!("invalid/{}", r["name"])) else { continue };
        let before = key(&s);
        s.program.instrs.reverse();
        assert_eq!(before, key(&s), "{}", r["name"]);
    }
}

/// For generators: the types of the inputs alone give the output state.
#[test]
fn transfer_derives_the_output() {
    let i: Instr = "m1: matmul x[tok, h/chip], W[h/chip, f] contract=h → y : {}".parse().unwrap();
    let ty = |s: &str| format!("ld1: load x ← ext → x : {s}").parse::<Instr>().unwrap().out.ty;
    // x is whole but is read cut
    let t = transfer(&i.op, &[&ty("{tok:8, h:4} ^ @node:0"), &ty("{h:4/chip, f:16}")]);
    assert_eq!((t.broken, t.open), (vec![], vec![]));
    let Some(Expected::Exact(s)) = t.expected else { panic!() };
    assert_eq!(s.to_string(), "{tok:8, f:16} +chip @node:0");
}
