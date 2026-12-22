//! Several programs in one file: reading, order, and the rules of SPEC 3.7.

mod common;

use common::{rows, text};
use moonlet::verify::*;
use moonlet::*;
use std::collections::BTreeSet;

fn sample(name: &str) -> SystemFile {
    let t = text(&format!("sections/{name}.system.moonlet"));
    let s = SystemFile::parse(name, &t).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), t, "{name}");
    s
}

/// Every sample breaks the rule of its row, and says so at a line of the program it is about. Two break none.
#[test]
fn samples_break_their_rule() {
    let rows = rows("sections.tsv");
    let mut wrong = vec![];
    for r in &rows {
        let (name, rule) = (&r["name"], &r["rule"]);
        let s = sample(name);
        let got = verify_file(&s).unwrap();
        let rules: BTreeSet<_> = got.violations.iter().map(|f| f.rule.to_string()).collect();
        if !(if rule == "-" { rules.is_empty() } else { rules.contains(rule) }) {
            wrong.push(format!("{name} ({rule}): {:?}", got.violations));
        }
        let lines: Vec<_> = s.to_string().lines().map(|l| l.trim().to_string()).collect();
        for f in &got.violations {
            let line = &lines[f.line - 1];
            match &f.at {
                Some(at) => assert!(line.starts_with(&format!("{}:{}: ", at.binary, at.id)), "{name}: {f}: {line}"),
                None => assert!(["program", "split", "return"].iter().any(|w| line.starts_with(w)), "{name}: {f}: {line}"),
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    let covered: BTreeSet<_> = rows.iter().map(|r| r["rule"].as_str()).collect();
    for rule in ["GR1", "GR2", "GR3", "GR4", "GR5", "GR6", "MV1", "MV2", "MV3", "MV4", "MV5"] {
        assert!(covered.contains(rule), "{rule}");
    }
}

#[test]
fn findings_name_the_program() {
    let r = verify_file(&sample("mv2-size")).unwrap();
    let f = r.violations.iter().find(|f| f.rule == Rule::MV2).unwrap();
    assert!(f.to_string().starts_with("MV2  train/pcie:mv1 (line 13): a move changes only how a value is split"), "{f}");
}

#[test]
fn what_a_program_sends() {
    let s = sample("prep-train");
    let sent = |name: &str| s.sent(&Name::new(name).unwrap()).iter().map(|(v, by)| format!("{v} {by}")).collect::<Vec<_>>();
    assert_eq!((sent("prep"), sent("train")), (vec!["x train/pcie:mv1".to_string()], vec![]));
}

/// The order is that of the whole file. If each program were ordered by itself, both moves would come first, and each of the
/// two devices would wait for a value that the other one makes only after its own move.
#[test]
fn the_order_is_that_of_the_whole_file() {
    let t = text("sections/ping-pong.system.moonlet");
    let ids = |s: &Section| s.program.instrs.iter().map(|p| p.instr.id.to_string()).collect::<Vec<_>>().join(" ");
    let s = sample("ping-pong");
    assert_eq!(s.sections.iter().map(ids).collect::<Vec<_>>(), ["ld1 e1 mv1 e2", "mv1 ld1 e1 e2"]);
    // it does not depend on the order in which the programs list their instructions
    let mut other = s.clone();
    other.sections.iter_mut().for_each(|s| s.program.instrs.sort_by(|a, b| a.binary.cmp(&b.binary)));
    assert_eq!(other.to_string(), t);

    // ordered alone, the first program starts with its move
    let alone = SystemFile::new(s.topology.clone(), vec![s.sections[0].clone()]);
    assert_eq!(ids(&alone.sections[0]), "mv1 ld1 e1 e2");
    let mv = t.lines().find(|l| l.contains("move v")).unwrap();
    let first = t.replace(&format!("{mv}\n"), "").replace("program a on cpu[0]\n", &format!("program a on cpu[0]\n{mv}\n"));
    let e = SystemFile::parse("x", &first).unwrap_err();
    assert!(e.line == 8 && e.reason.contains("canonical order has"), "{e}");
}

/// What the older reader accepts is still the same type, and it refuses the rest.
#[test]
fn one_program_without_a_name_is_a_system() {
    let t = text("valid/hidden-chip.system.moonlet");
    let (one, file) = (System::parse("x", &t).unwrap(), SystemFile::parse("x", &t).unwrap());
    assert_eq!((SystemFile::from(one.clone()), file.to_string()), (file.clone(), t));
    assert_eq!(verify_system(&one).unwrap(), verify_file(&file).unwrap());
    for name in ["prep-train", "gr1-no-name"] {
        assert!(System::parse("x", &text(&format!("sections/{name}.system.moonlet"))).is_err());
    }
}

#[test]
fn reading_is_strict() {
    let t = text("sections/prep-train.system.moonlet");
    for (from, to, why) in [
        ("program prep on cpu[0]", "program prep  on cpu[0]", "expected"),
        ("program prep on cpu[0]", "program prep on cpu", "expected"),
        ("\n\nprogram train", "\nprogram train", ""),
        ("from=prep", "from = prep", "missing field from="),
        ("after(prep/cpu:m1)", "after(prep/ cpu:m1)", "expected"),
        ("  return y\n", "  return y\n\n", ""),
    ] {
        assert_eq!(t.matches(from).count(), 1, "{from}");
        let e = SystemFile::parse("x", &t.replace(from, to)).unwrap_err();
        assert!(e.reason.contains(why), "{from:?} → {to:?}: {e}");
    }
}
