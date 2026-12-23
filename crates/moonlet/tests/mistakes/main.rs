//! Programs with one mistake each, and what the verifier says about them.
//!
//! A case names a file of `corpus/valid` or `corpus/sections`, the rule that is broken, and what to change so that it is. The files:
//!
//! | File | What is wrong |
//! |---|---|
//! | `grammar`, `marks`, `operands`, `compute`, `padding`, `communication`, `stages` | can be seen in the program section alone |
//! | `topology` | needs the topology too |
//! | `programs` | is between the programs of one file |
//! | `loops` | is inside of a loop, or between it and what is around it |
//! | `pieces` | is about a loop that goes through the pieces of an axis |
//! | `memory` | is about the memory that a value is in |
//! | `values` | only computed values show it |
//! | `undecided` | not decided whether it is a mistake |
//!
//! `coverage` checks that every rule has a sample.

mod communication;
mod compute;
mod coverage;
mod grammar;
mod loops;
mod marks;
mod memory;
mod operands;
mod padding;
mod pieces;
mod programs;
mod stages;
mod topology;
mod undecided;
mod values;

#[path = "../common/mod.rs"]
mod common;

use moonlet::verify::{verify_system, SystemFinding, SystemReport};
use moonlet::{ParseError, System};
use std::collections::{BTreeMap, BTreeSet};
use test_case::test_case;

/// One change of a file. Instructions are named as in `after(…)`: `chip:m1`, and with several programs `train/chip:m1`.
#[derive(Clone, Copy)]
enum Edit {
    Change(&'static str, &'static str, &'static str),
    Line(&'static str),
    Delete(&'static str),
    Add(&'static str),
    Everywhere(&'static str, &'static str),
    Frame(&'static str, &'static str),
}

/// In this instruction, `old` becomes `new`.
const fn change(at: &'static str, old: &'static str, new: &'static str) -> Edit {
    Edit::Change(at, old, new)
}

/// This line takes the place of the one with the same name.
const fn line(new: &'static str) -> Edit {
    Edit::Line(new)
}

/// Without this instruction.
const fn delete(at: &'static str) -> Edit {
    Edit::Delete(at)
}

/// With one more line.
const fn add(new: &'static str) -> Edit {
    Edit::Add(new)
}

/// In all instructions, `old` becomes `new`.
const fn everywhere(old: &'static str, new: &'static str) -> Edit {
    Edit::Everywhere(old, new)
}

/// In the topology, `old` becomes `new`.
const fn topology(old: &'static str, new: &'static str) -> Edit {
    Edit::Frame(old, new)
}

/// In the lines `program`, `split` and `return`, `old` becomes `new`.
const fn program(old: &'static str, new: &'static str) -> Edit {
    Edit::Frame(old, new)
}

/// One instruction: the number of its program in the file, and the line without the name of the program.
type Line = (usize, String);

/// The text of a file of `corpus` with these changes, its lines in canonical order again, so that the order is never a second mistake.
/// A change that changes nothing panics.
fn edited(file: &str, edits: &[Edit]) -> String {
    let text = common::text(&format!("{file}.system.moonlet"));
    let is_frame = |l: &str| !l.starts_with("  ") || l.starts_with("  split ") || l.starts_with("  return ");
    // the topology and what is around the instructions, and the instructions
    let (top, programs) = text.split_at(text.find("\nprogram").unwrap());
    let mut frame = top.to_string();
    let (mut names, mut lines): (Vec<String>, Vec<Line>) = (vec![], vec![]);
    for l in programs.lines() {
        if is_frame(l) {
            names.extend(l.strip_prefix("program").map(|l| program_name(l).to_string()));
            frame += &format!("{l}\n");
        } else {
            lines.push((names.len() - 1, l[2..].to_string()));
        }
    }

    let replaced = |text: &str, old: &str, new: &str| {
        assert!(text.contains(old) && old != new, "there is no '{old}' to change in: {text}");
        text.replace(old, new)
    };
    // `train/chip:m1 …` is `chip:m1 …` of the program `train`
    let placed = |text: &str| {
        let (of, line) = name(text).split_once('/').map_or(("", text), |(of, _)| (of, &text[of.len() + 1..]));
        (names.iter().position(|n| n == of).unwrap_or_else(|| panic!("no program '{of}'")), line.to_string())
    };
    let find = |lines: &[Line], at: &str| {
        let (of, at) = placed(at);
        let all: Vec<_> = (0..lines.len()).filter(|k| lines[*k].0 == of && name(&lines[*k].1) == at).collect();
        assert_eq!(all.len(), 1, "lines with the name {at}");
        all[0]
    };
    for e in edits {
        match *e {
            Edit::Change(at, old, new) => {
                let k = find(&lines, at);
                lines[k].1 = replaced(&lines[k].1, old, new);
            }
            Edit::Line(new) => {
                let (k, new) = (find(&lines, name(new)), placed(new));
                assert_ne!(lines[k], new, "the line is the same as before");
                lines[k] = new;
            }
            Edit::Delete(at) => drop(lines.remove(find(&lines, at))),
            Edit::Add(new) => lines.push(placed(new)),
            Edit::Everywhere(old, new) => {
                assert!(lines.iter().any(|(_, l)| l.contains(old)) && old != new, "there is no '{old}' to change");
                lines.iter_mut().for_each(|(_, l)| *l = l.replace(old, new));
            }
            Edit::Frame(old, new) => frame = replaced(&frame, old, new),
        }
    }

    let (top, programs) = frame.split_at(frame.find("\nprogram").unwrap());
    let programs: Vec<&str> = programs[1..].trim_end().split("\n\n").collect();
    assert!(lines.iter().all(|(of, _)| *of < programs.len()), "instructions of a program that is not there");
    let leaf = top.lines().find_map(|l| l.strip_prefix("  level ")?.strip_suffix(" device")).unwrap();
    let heads: Vec<Head> = programs.iter().map(|p| Head::new(p.lines().next().unwrap(), leaf)).collect();
    let once = in_order(&heads, &lines);
    let lines = in_order(&heads, &once);
    let mut text = top.to_string();
    for (k, p) in programs.iter().enumerate() {
        let (returns, before): (Vec<&str>, Vec<&str>) = p.lines().partition(|l| l.starts_with("  return "));
        text += "\n";
        before.iter().for_each(|l| text += &format!("{l}\n"));
        lines.iter().filter(|l| l.0 == k).for_each(|(_, l)| text += &format!("  {l}\n"));
        returns.iter().for_each(|l| text += &format!("{l}\n"));
    }
    text
}

/// `chip:m1` of `chip:m1: matmul …`.
fn name(line: &str) -> &str {
    line.split(": ").next().unwrap()
}

/// `prep` of ` prep on cpu[0]`, and nothing if the program has no name.
fn program_name(head: &str) -> &str {
    head.trim().split(' ').next().unwrap()
}

/// What the line `program` says: the name, and the binary of its devices, which is the last one in the order.
struct Head {
    name: String,
    leaf: String,
}

impl Head {
    fn new(line: &str, leaf: &str) -> Head {
        let on = line.split_once(" on ").map_or(leaf, |(_, on)| on.split('[').next().unwrap());
        Head { name: program_name(&line["program".len()..]).into(), leaf: on.into() }
    }
}

/// One pass of the procedure of SPEC 1.2 and 1.4, written a second time here.
fn in_order(heads: &[Head], lines: &[Line]) -> Vec<Line> {
    // one queue for each binary of each program
    let queue = |(of, l): &Line| {
        let binary = l.split(':').next().unwrap().to_string();
        (binary == heads[*of].leaf, *of, binary)
    };
    let mut queues: BTreeMap<_, Vec<Line>> = BTreeMap::new();
    lines.iter().for_each(|l| queues.entry(queue(l)).or_default().push(l.clone()));
    let mut out = vec![];
    while queues.values().any(|q| !q.is_empty()) {
        let left: BTreeSet<_> = queues.values().flatten().map(|(of, l)| (*of, name(l))).collect();
        let ready = |(own, l): &&Line| {
            let after = l.split_once("  after(").map_or("", |(_, a)| a.trim_end_matches(')'));
            !after.split(", ").any(|a| {
                let (of, a) = match a.split_once('/') {
                    Some((of, a)) => (heads.iter().position(|h| h.name == of), a),
                    None => (Some(*own), a),
                };
                // a layer is a number; anything else after '@' is a mistake and not a part of the name
                let known = a.split_once('@').filter(|(_, l)| l.parse::<u64>().is_err()).map_or(a, |(a, _)| a);
                of.is_some_and(|of| left.contains(&(of, known)))
            })
        };
        let heads = || queues.values().filter_map(|q| q.first());
        let next = heads().find(ready).or_else(|| queues.values().flatten().find(ready)).or_else(|| heads().next()).unwrap().clone();
        let from = queues.get_mut(&queue(&next)).unwrap();
        from.remove(from.iter().position(|l| *l == next).unwrap());
        out.push(next);
    }
    out
}

/// A program with a mistake. `Err` if it cannot even be read.
struct Broken {
    base: String,
    system: Result<System, ParseError>,
}

fn broken(base: &str, edits: &[Edit]) -> Broken {
    let text = edited(&format!("valid/{base}"), edits);
    let system = System::parse(base, &text);
    if let Ok(s) = &system {
        assert_eq!(s.to_string(), text, "text that can be read prints back unchanged");
        common::twins::same_judgement(&text, &moonlet::ops::known());
    }
    Broken { base: base.into(), system }
}

fn rules(found: &[SystemFinding]) -> BTreeSet<String> {
    found.iter().map(|f| f.rule.to_string()).collect()
}

fn shown(found: &[SystemFinding]) -> String {
    found.iter().map(|f| format!("\n  {f}")).collect()
}

/// Whether this is a rule of SPEC 3.5: those need the topology.
fn needs_topology(rule: &str) -> bool {
    rule.strip_prefix('L').is_some_and(|n| n.parse::<u8>().is_ok())
}

impl Broken {
    /// What the verifier finds. It must not depend on the order in which the program lists its instructions.
    fn report(self, rule: &str) -> SystemReport {
        let mut system = self.system.unwrap_or_else(|e| panic!("cannot be read: {e}"));
        let report = verify_system(&system).unwrap();
        // the place of these is by definition the 'second' line, or one point of a cycle
        if !["F3", "F4", "F6", "N2"].contains(&rule) {
            let places = |f: &[SystemFinding]| f.iter().map(|f| (f.rule, f.at.clone())).collect::<BTreeSet<_>>();
            system.program.instrs.reverse();
            let other = verify_system(&system).unwrap();
            assert_eq!(places(&report.violations), places(&other.violations), "violations in another order of lines");
            assert_eq!(places(&report.notes), places(&other.notes), "notes in another order of lines");
        }
        report
    }

    /// The text breaks a rule of the grammar, or uses an instruction that does not exist.
    fn cannot_be_read(self, rule: &str) {
        let e = self.system.expect_err("it can be read");
        assert_eq!(e.rule.unwrap().to_string(), rule, "{e}");
    }

    fn breaks(self, rule: &str) {
        assert!(!needs_topology(rule), "{rule} belongs in topology.rs");
        self.violates(rule);
    }

    fn does_not_fit_the_topology(self, rule: &str) {
        assert!(needs_topology(rule), "{rule} does not belong in topology.rs");
        self.violates(rule);
    }

    fn violates(self, rule: &str) {
        let found = self.report(rule).violations;
        assert!(rules(&found).contains(rule), "{rule} is not among the violations:{}", shown(&found));
    }

    fn finds_nothing(self) {
        assert_eq!(self.report("").violations, []);
    }

    /// No violation, but a note that the program without the mistake does not have.
    fn only_notes(self, rule: &str) {
        let before = verify_system(&common::valid(&self.base)).unwrap().notes;
        let report = self.report(rule);
        assert_eq!(report.violations, []);
        let new: Vec<_> = report.notes.into_iter().filter(|n| before.iter().all(|b| (b.rule, &b.at) != (n.rule, &n.at))).collect();
        assert!(rules(&new).contains(rule), "{rule} is not among the new notes:{}", shown(&new));
    }
}

// Files whose lines have an indentation of their own. A case changes the text as it stands.

/// The text of a file of `corpus` with every `old` replaced once, each of which must be there.
fn changed(file: &str, edits: &[(&str, &str)]) -> String {
    let text = common::text(&format!("{file}.system.moonlet"));
    edits.iter().fold(text, |text, (old, new)| {
        assert!(text.contains(old) && old != new, "there is no '{old}' to change");
        text.replacen(old, new, 1)
    })
}

/// The violations of the changed file. They must include one of `rule`.
fn found(file: &str, rule: &str, edits: &[(&str, &str)]) -> Vec<SystemFinding> {
    let text = changed(file, edits);
    let s = System::parse(file, &text).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), text);
    common::twins::same_judgement(&text, &moonlet::ops::known());
    let found = verify_system(&s).unwrap().violations;
    assert!(rules(&found).contains(rule), "{rule} is not among the violations:{}", shown(&found));
    // each one says the line that it is about
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    for f in &found {
        let line = lines[f.line - 1];
        match &f.at {
            Some(at) => assert!(line.starts_with(&format!("{}:{}: ", at.binary, at.id)), "{f}: {line}"),
            None => assert!(line.starts_with("yield ") || line.starts_with("return "), "{f}: {line}"),
        }
    }
    found
}

/// The file has no mistake, and nothing is noted about it.
fn nothing_found(file: &str) {
    let text = changed(file, &[]);
    let s = System::parse(file, &text).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), text);
    let r = verify_system(&s).unwrap();
    assert_eq!((r.violations, r.notes), (vec![], vec![]));
}

#[test_case(change("chip:m1", "+node", "^node"); "text that is not there")]
#[test_case(change("chip:m9", "+chip", "^"); "an instruction that does not exist")]
#[test_case(line("chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64"); "the same line")]
#[test_case(delete("chip:m9"); "nothing to delete")]
#[test_case(everywhere("+node", "^node"); "nowhere")]
#[test_case(topology("chip × 4", "chip × 2"); "not in the topology")]
#[test_case(delete("train/chip:m1"); "a program that does not exist")]
#[should_panic]
fn a_change_that_changes_nothing_is_a_mistake_in_the_test(edit: Edit) {
    edited("valid/hidden-chip", &[edit]);
}
