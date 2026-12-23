//! Programs with one mistake each, and what the verifier says about them.
//!
//! A case names a program of `corpus/valid`, the rule that is broken, and what to change so that it is. The files:
//!
//! | File | What is wrong |
//! |---|---|
//! | `grammar`, `marks`, `operands`, `compute`, `padding`, `communication`, `stages` | can be seen in the program section alone |
//! | `topology` | needs the topology too |
//! | `values` | only computed values show it |
//! | `undecided` | not decided whether it is a mistake |

mod communication;
mod compute;
mod grammar;
mod marks;
mod operands;
mod padding;
mod stages;
mod topology;
mod undecided;
mod values;

#[path = "../common/mod.rs"]
mod common;

use moonlet::verify::{verify_system, SystemFinding, SystemReport};
use moonlet::{ParseError, System};
use std::collections::BTreeSet;
use test_case::test_case;

/// One change of a program. Instructions are named as in `after(…)`: `chip:m1`.
#[derive(Clone, Copy)]
enum Edit {
    Change(&'static str, &'static str, &'static str),
    Line(&'static str),
    Delete(&'static str),
    Add(&'static str),
    Everywhere(&'static str, &'static str),
    Topology(&'static str, &'static str),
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
    Edit::Topology(old, new)
}

/// The text of the program `base` with these changes, its lines in canonical order again, so that the order is never a second mistake.
/// A change that changes nothing panics.
fn edited(base: &str, edits: &[Edit]) -> String {
    let text = common::text(&format!("valid/{base}.system.moonlet"));
    let (top, program) = text.split_once("\nprogram\n").unwrap();
    let mut top = top.to_string();
    let (rest, returns) = program.trim_end().rsplit_once('\n').unwrap();
    let (splits, mut lines): (Vec<_>, Vec<_>) = rest.lines().map(|l| l[2..].to_string()).partition(|l| l.starts_with("split "));

    let replaced = |text: &str, old: &str, new: &str| {
        assert!(text.contains(old) && old != new, "there is no '{old}' to change in: {text}");
        text.replace(old, new)
    };
    let find = |lines: &[String], at: &str| {
        let all: Vec<_> = (0..lines.len()).filter(|k| name(&lines[*k]) == at).collect();
        assert_eq!(all.len(), 1, "lines with the name {at}");
        all[0]
    };
    for e in edits {
        match *e {
            Edit::Change(at, old, new) => {
                let k = find(&lines, at);
                lines[k] = replaced(&lines[k], old, new);
            }
            Edit::Line(new) => {
                let k = find(&lines, name(new));
                assert_ne!(lines[k], new, "the line is the same as before");
                lines[k] = new.to_string();
            }
            Edit::Delete(at) => drop(lines.remove(find(&lines, at))),
            Edit::Add(new) => lines.push(new.to_string()),
            Edit::Everywhere(old, new) => lines = replaced(&lines.join("\n"), old, new).lines().map(String::from).collect(),
            Edit::Topology(old, new) => top = replaced(&top, old, new),
        }
    }

    // the leaf is the last binary
    let leaf = top.lines().find_map(|l| l.strip_prefix("  level ")?.strip_suffix(" device")).unwrap();
    let binary = |l: &str| l.split(':').next().unwrap().to_string();
    let binaries: BTreeSet<_> = lines.iter().map(|l| (binary(l) == leaf, binary(l))).collect();
    let queues = |lines: &[String]| binaries.iter().map(|(_, b)| lines.iter().filter(|l| binary(l) == *b).cloned().collect()).collect();
    let once = in_order(queues(&lines));
    let lines = in_order(queues(&once));
    let program: String = splits.iter().chain(&lines).map(|l| format!("  {l}\n")).collect();
    format!("{top}\nprogram\n{program}{returns}\n")
}

/// `chip:m1` of `chip:m1: matmul …`.
fn name(line: &str) -> &str {
    line.split(": ").next().unwrap()
}

/// One pass of the procedure of SPEC 1.2, written a second time here. Every queue has the lines of one binary.
fn in_order(mut queues: Vec<Vec<String>>) -> Vec<String> {
    let mut out = vec![];
    while queues.iter().any(|q| !q.is_empty()) {
        let left: BTreeSet<_> = queues.iter().flatten().map(|l| name(l)).collect();
        let ready = |l: &&String| {
            let after = l.split_once("  after(").map_or("", |(_, a)| a.trim_end_matches(')'));
            // a layer is a number; anything else after '@' is a mistake and not a part of the name
            let known = |a: &str| a.split_once('@').filter(|(_, l)| l.parse::<u64>().is_err()).map_or(a.to_string(), |(a, _)| a.to_string());
            !after.split(", ").any(|a| left.contains(&*known(a)))
        };
        let heads = || queues.iter().filter_map(|q| q.first());
        let next = heads().find(ready).or_else(|| queues.iter().flatten().find(ready)).or_else(|| heads().next()).unwrap().clone();
        let queue = queues.iter_mut().find(|q| q.contains(&next)).unwrap();
        queue.remove(queue.iter().position(|l| *l == next).unwrap());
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
    let text = edited(base, edits);
    let system = System::parse(base, &text);
    if let Ok(s) = &system {
        assert_eq!(s.to_string(), text, "text that can be read prints back unchanged");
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

#[test_case(change("chip:m1", "+node", "^node"); "text that is not there")]
#[test_case(change("chip:m9", "+chip", "^"); "an instruction that does not exist")]
#[test_case(line("chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64"); "the same line")]
#[test_case(delete("chip:m9"); "nothing to delete")]
#[test_case(everywhere("+node", "^node"); "nowhere")]
#[test_case(topology("chip × 4", "chip × 2"); "not in the topology")]
#[should_panic]
fn a_change_that_changes_nothing_is_a_mistake_in_the_test(edit: Edit) {
    edited("hidden-chip", &[edit]);
}
