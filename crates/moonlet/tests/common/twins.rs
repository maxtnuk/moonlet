//! The instructions of `standard.ops` are not special: a file that defines the same ones under other names is judged the same.

use moonlet::dtype::Precision;
use moonlet::ops::Instructions;
use moonlet::verify::{Rule, SystemFinding};
use moonlet::{Op, Placed, SystemFile, Type};
use std::collections::{BTreeMap, BTreeSet};

pub const LINES: &str = include_str!("../../src/ops/standard.ops");

/// Put before the name of an instruction.
const TWIN: &str = "twin_";

pub fn names() -> impl Iterator<Item = &'static str> {
    LINES.lines().map(|l| l["op ".len()..].split(' ').next().unwrap())
}

/// What an `op` line cannot say, so that the twin is judged in another way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Differs {
    /// `rotate_half` needs an even size (PM3).
    OddSize,
    /// `select` needs an entry that is there (SL1).
    NoSuchEntry,
    /// `convert` changes the element type.
    Converts,
    /// `sqrt` and `reciprocal` refuse whole numbers (DT5).
    WholeNumbers,
    /// `select` keeps an element type whose values cannot be added.
    CannotBeAdded,
}

pub const ALL: [Differs; 5] = [Differs::OddSize, Differs::NoSuchEntry, Differs::Converts, Differs::WholeNumbers, Differs::CannotBeAdded];

/// The text with every instruction of `standard.ops` under another name, which it defines.
fn twin(text: &str) -> String {
    let (top, programs) = text.split_at(text.find("\n\nprogram").expect("a program"));
    let mut used = BTreeSet::new();
    let lines: Vec<String> = programs.lines().map(|l| match l.trim_start().split(' ').nth(1).and_then(|name| names().find(|n| *n == name)) {
        Some(name) if l.starts_with("  ") && l.contains(" → ") => {
            used.insert(name);
            l.replacen(&format!(": {name} "), &format!(": {TWIN}{name} "), 1)
        }
        _ => l.to_string(),
    }).collect();
    // the topology can say in which memory an instruction computes
    let mut named = |l: &str| -> String {
        let words = l.split(' ').map(|w| match names().find(|n| *n == w.trim_end_matches(',')) {
            Some(name) => {
                used.insert(name);
                format!("{TWIN}{w}")
            }
            None => w.to_string(),
        });
        words.collect::<Vec<_>>().join(" ")
    };
    let top = top.lines().map(|l| if l.starts_with("  compute ") { named(l) } else { l.to_string() }).collect::<Vec<_>>().join("\n");
    let defs: Vec<String> = LINES.lines().zip(names()).filter(|(_, n)| used.contains(n)).map(|(l, n)| l.replacen(n, &format!("{TWIN}{n}"), 1)).collect();
    // a file can have definitions of its own
    let gap = if top.contains("\n\nop ") { "\n" } else { "\n\n" };
    let defs = if defs.is_empty() { String::new() } else { gap.to_string() + &defs.join("\n") };
    format!("{top}{defs}{}\n", lines.join("\n"))
}

/// Everything that is said about each line: the rule and the words, and whether it is a violation.
type Said = BTreeMap<String, Vec<(bool, Rule, String)>>;

fn said(file: &SystemFile) -> Said {
    let r = file.verify().unwrap();
    let mut all = Said::new();
    let mut add = |bad: bool, f: &SystemFinding| {
        let at = f.at.as_ref().map_or("a line without a name".to_string(), |a| a.to_string());
        // the definitions move the lines after them
        let detail = f.detail.replace(TWIN, "").replace("(line ", "but line ").split_inclusive("but line ").map(|w| w.trim_start_matches(|c: char| c.is_ascii_digit()).to_string()).collect();
        all.entry(at).or_default().push((bad, f.rule, detail));
    };
    r.violations.iter().for_each(|f| add(true, f));
    r.notes.iter().for_each(|f| add(false, f));
    all.values_mut().for_each(|v| v.sort());
    all
}

/// Why the twin of this line can be judged in another way, if it can.
fn reason(op: &Op, made: &[&Type], out: &Type, said: &[(bool, Rule, String)]) -> Option<Differs> {
    let has = |rule| said.iter().any(|s| s.1 == rule);
    match op.mnemonic() {
        "rotate_half" if has(Rule::PM3) => Some(Differs::OddSize),
        "select" if has(Rule::SL1) => Some(Differs::NoSuchEntry),
        "convert" if made[0].elem != out.elem || !out.elem.dtype.supports_addition() => Some(Differs::Converts),
        "sqrt" | "reciprocal" if made[0].elem.dtype.precision() == Precision::Integer => Some(Differs::WholeNumbers),
        "select" if !made[0].elem.dtype.supports_addition() => Some(Differs::CannotBeAdded),
        _ => None,
    }
}

/// The lines, also those inside of loops, with the types of what they read.
fn lines(file: &SystemFile) -> Vec<(String, &Op, Vec<&Type>, &Type)> {
    fn walk<'a>(all: &'a [Placed], out: &mut Vec<&'a Placed>) {
        for p in all {
            out.push(p);
            p.instr.bodies.iter().for_each(|b| walk(&b.lines, out));
        }
    }
    let mut found = vec![];
    for s in &file.sections {
        let mut placed = vec![];
        walk(&s.program.instrs, &mut placed);
        let types: BTreeMap<String, &Type> = placed.iter().flat_map(|p| p.instr.outs()).map(|o| (o.name.to_string(), &o.ty)).collect();
        for p in placed {
            let made = p.instr.op.inputs().iter().filter_map(|v| types.get(&v.to_string()).copied()).collect();
            found.push((format!("{}:{}", p.binary, p.instr.id), &p.instr.op, made, &p.instr.out.ty));
        }
    }
    found
}

/// Judges the file and its twin. Panics if they are judged in another way without a reason. Returns the reasons that there were.
pub fn same_judgement(text: &str, known: &Instructions) -> BTreeSet<Differs> {
    let read = |text: &str| SystemFile::parse_with("t", text, known).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let (file, other) = (read(text), read(&twin(text)));
    let (one, two) = (said(&file), said(&other));
    let (all, mut reasons) = (lines(&file), BTreeSet::new());
    for at in one.keys().chain(two.keys()).collect::<BTreeSet<_>>() {
        let (a, b) = (one.get(at).cloned().unwrap_or_default(), two.get(at).cloned().unwrap_or_default());
        if a != b {
            // an instruction is named with its program if that has a name
            let mut here = all.iter().filter(|l| l.0 == at.rsplit('/').next().unwrap());
            let rules = |said: &[(bool, Rule, String)]| said.iter().map(|s| (s.0, s.1)).collect::<Vec<_>>();
            if here.clone().any(|l| l.1.mnemonic() == "convert") && rules(&a) == rules(&b) {
                continue; // OP2 says no element type if any will do
            }
            let why = here.find_map(|(_, op, made, out)| reason(op, made, out, &a));
            reasons.insert(why.unwrap_or_else(|| panic!("{at} is judged in another way:\n  {a:?}\n  {b:?}\n{text}")));
        }
    }
    reasons
}
