//! Several programs in one file: reading, order, and the rules of SPEC 3.7.

mod common;

use common::text;
use moonlet::{Name, Section, System, SystemFile};
use moonlet::verify::{verify_file, verify_system, Rule};
use test_case::test_case;

fn sample(name: &str) -> SystemFile {
    let t = text(&format!("sections/{name}.system.moonlet"));
    let s = SystemFile::parse(name, &t).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), t, "{name}");
    s
}

/// The files without mistakes. `mistakes/programs.rs` breaks each rule of SPEC 3.7 in them.
#[test_case("prep-train"; "one cpu computes what two chips use")]
#[test_case("ping-pong"; "two programs that send to each other")]
fn no_violation(name: &str) {
    assert_eq!(verify_file(&sample(name)).unwrap().violations, []);
}

#[test]
fn findings_name_the_program() {
    let t = text("sections/prep-train.system.moonlet").replace("move x from=prep → x : {tok:8", "move x from=prep → x : {tok:4");
    let r = verify_file(&SystemFile::parse("x", &t).unwrap()).unwrap();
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
    assert!(e.line == 8 && e.reason.to_string().contains("canonical order has"), "{e}");
}

/// What the older reader accepts is still the same type, and it refuses the rest.
#[test]
fn one_program_without_a_name_is_a_system() {
    let t = text("valid/hidden-chip.system.moonlet");
    let (one, file) = (System::parse("x", &t).unwrap(), SystemFile::parse("x", &t).unwrap());
    assert_eq!((SystemFile::from(one.clone()), file.to_string()), (file.clone(), t));
    assert_eq!(verify_system(&one).unwrap(), verify_file(&file).unwrap());
    let two = text("sections/prep-train.system.moonlet");
    let no_name = two.replace("program train on chip[0..1]", "program");
    assert_ne!(two, no_name);
    assert!(System::parse("x", &two).is_err() && System::parse("x", &no_name).is_err());
}

#[test_case("program prep on cpu[0]", "program prep  on cpu[0]", "expected"; "two spaces")]
#[test_case("program prep on cpu[0]", "program prep on cpu", "expected"; "no devices")]
#[test_case("\n\nprogram train", "\nprogram train", ""; "no blank line between programs")]
#[test_case("from=prep", "from = prep", "missing field from="; "spaces in a field")]
#[test_case("after(prep/cpu:m1)", "after(prep/ cpu:m1)", "expected"; "a space after the name of a program")]
#[test_case("  return y\n", "  return y\n\n", ""; "a blank line at the end")]
fn reading_is_strict(from: &str, to: &str, why: &str) {
    let t = text("sections/prep-train.system.moonlet");
    assert_eq!(t.matches(from).count(), 1, "{from}");
    let e = SystemFile::parse("x", &t.replace(from, to)).unwrap_err();
    assert!(e.reason.to_string().contains(why), "{e}");
}
