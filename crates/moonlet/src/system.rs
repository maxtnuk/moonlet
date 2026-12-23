//! System IR: topology and program in one file (grammar in `SPEC.md` 1.2). Files with several programs are in [`crate::sections`].
//!
//! Reading is strict: one space or one line out of canonical form is an error, so text that parses prints back byte for byte.
//! Only a [`Decimal`](crate::Decimal) can be written in several ways.
//! Binaries without instructions are not written; the topology says which exist ([`crate::topology::Graph::binaries`]).

mod split;

pub use split::Split;

use crate::error::{ParseError, ParseReason, TopologyError};
use crate::ops::{self, Instructions, OpDef};
use crate::ops::Kind;
use crate::parse::{alone, head, list, op_def, placed, read, value_name, Fail, Signs};
use crate::rule::Rule;
use crate::sections::{Head, Section, SystemFile};
use crate::topology::Topology;
use crate::types::{BinaryName, Body, Instr, InstrId, InstrRef, Name, ValueName};
use crate::verify::{first_program, Levels};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;
use winnow::error::ErrMode;
use winnow::Parser;

/// A topology and the program that runs on it: the content of one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct System {
    pub topology: Topology,
    /// The definitions that the file brings (`op` lines), so that any program can read it. **Provisional** (SPEC 1.5).
    pub ops: Vec<Arc<OpDef>>,
    pub program: Program,
    /// The final outputs, in the order of the text. At least one.
    pub returns: Vec<ValueName>,
}

/// The program of a [`System`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Program {
    /// Levels that the placement uses as several digits.
    pub splits: Vec<Split>,
    /// In canonical order when read from text; see [`Program::order`].
    pub instrs: Vec<Placed>,
}

/// An instruction and the binary that executes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    pub binary: BinaryName,
    pub instr: Instr,
}

impl System {
    /// Puts the instructions in canonical order. There are no `op` lines; set [`System::ops`] to write some.
    pub fn new(topology: Topology, mut program: Program, returns: Vec<ValueName>) -> System {
        let order = program.order(&topology.device);
        program.instrs = order.into_iter().map(|i| program.instrs[i].clone().arranged()).collect();
        System { topology, ops: vec![], program, returns }
    }

    /// What the topology rules need: the levels of the topology plus the digits this program splits them into.
    pub fn levels(&self) -> Result<Levels, TopologyError> {
        self.program.levels(&self.topology)
    }

    /// Reads the text of one file. `file` is the name to use in errors. An error if the file has named programs; [`SystemFile`] reads those.
    pub fn parse(file: &str, text: &str) -> Result<System, ParseError> {
        System::parse_with(file, text, &ops::known())
    }

    /// Like [`System::parse`], with another table of instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<System, ParseError> {
        let f = SystemFile::parse_with(file, text, known)?;
        let line = first_program(&f.topology, f.ops.len());
        let (topology, ops) = (f.topology, f.ops);
        match <[Section; 1]>::try_from(f.sections) {
            Ok([Section { head: None, program, returns }]) => Ok(System { topology, ops, program, returns }),
            _ => {
                Err(ParseError { file: file.to_string(), line, column: 0, reason: ParseReason::NamedPrograms, rule: None })
            }
        }
    }

    pub(crate) fn part(&self) -> Part<'_> {
        Part { head: None, program: &self.program, returns: &self.returns }
    }
}

/// One program of a file, whichever type holds it.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub(crate) head: Option<&'a Head>,
    pub(crate) program: &'a Program,
    /// Empty if it returns nothing.
    pub(crate) returns: &'a [ValueName],
}

impl<'a> Part<'a> {
    pub(crate) fn name(&self) -> Option<&'a Name> {
        self.head.map(|h| &h.name)
    }
}

impl Program {
    /// The levels of an unnamed program: those of the topology, with the digits of the `split` lines.
    pub(crate) fn levels(&self, topology: &Topology) -> Result<Levels, TopologyError> {
        let mut levels = topology.levels()?;
        for l in &mut levels.levels {
            if let Some(s) = self.splits.iter().find(|s| s.level == l.name) {
                l.parts = s.parts.clone();
            }
        }
        Ok(levels)
    }

    /// The canonical order of instructions (SPEC 1.2). An instruction always comes after those its `after` names (except in an `after` cycle).
    ///
    /// Keeps the current order within each binary and looks only at the first remaining instruction of each. Among those whose
    /// dependencies are all written, takes a binary other than the leaf first, then the smallest binary name.
    pub fn order(&self, leaf: &Name) -> Vec<usize> {
        in_block(leaf.as_str(), &self.instrs)
    }

    /// All instructions, also those inside of others, which come directly after the one that they are in.
    pub fn every(&self) -> Vec<&Placed> {
        let mut all = vec![];
        self.instrs.iter().for_each(|p| p.collect(&mut all));
        all
    }

    /// How many lines of text the instructions have.
    pub(crate) fn height(&self) -> usize {
        self.instrs.iter().map(|p| p.instr.height()).sum()
    }
}

/// The canonical order of lines that belong together: a program, or the lines inside of an instruction.
pub(crate) fn in_block(leaf: &str, lines: &[Placed]) -> Vec<usize> {
    Lines { items: lines.iter().map(|p| (0, p)).collect(), leaves: vec![leaf], names: vec![None] }.order()
}

/// The canonical order of all programs of a file together, as (program, instruction). `device` is the kind of device of an unnamed program.
pub(crate) fn order(device: &Name, parts: &[Part]) -> Vec<(usize, usize)> {
    let all = Lines {
        items: parts.iter().enumerate().flat_map(|(k, p)| p.program.instrs.iter().map(move |i| (k, i))).collect(),
        leaves: parts.iter().map(|p| p.head.map_or(device, |h| &h.on.kind).as_str()).collect(),
        names: parts.iter().map(|p| p.name()).collect(),
    };
    let starts: Vec<usize> = parts.iter().scan(0, |at, p| Some(std::mem::replace(at, *at + p.program.instrs.len()))).collect();
    all.order().into_iter().map(|i| (all.items[i].0, i - starts[all.items[i].0])).collect()
}

/// The instructions of all programs of a file, one program after the other.
struct Lines<'a> {
    /// (program, instruction)
    items: Vec<(usize, &'a Placed)>,
    /// The binary that computes, per program.
    leaves: Vec<&'a str>,
    names: Vec<Option<&'a Name>>,
}

impl Lines<'_> {
    fn order(&self) -> Vec<usize> {
        let (waits, readers) = self.waiting();
        let queues = self.queues(0..self.items.len());
        // If the order within a binary contradicts after, one pass corrects it, but only a second pass from the corrected
        // order gives an order that stays fixed when repeated. If nothing contradicts, the first pass changes no queue.
        let once = merge(&queues, waits.clone(), &readers);
        let again = self.queues(once.iter().copied());
        if again == queues { once } else { merge(&again, waits, &readers) }
    }

    /// The instructions of every binary, in the order of `seq`: the leaf last, then in the order of the programs, then by name.
    fn queues(&self, seq: impl Iterator<Item = usize>) -> Vec<Vec<usize>> {
        let mut queues: BTreeMap<(bool, usize, &BinaryName), Vec<usize>> = BTreeMap::new();
        for i in seq {
            let (k, p) = self.items[i];
            queues.entry((p.binary.as_str() == self.leaves[k], k, &p.binary)).or_default().push(i);
        }
        queues.into_values().collect()
    }

    /// For how many instructions each one waits, and which ones wait for it. An after that names a missing one (F5) is not waited for.
    fn waiting(&self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let n = self.items.len();
        let mut by_id: HashMap<(usize, &BinaryName, &InstrId), Vec<usize>> = HashMap::with_capacity(n);
        for (i, (k, p)) in self.items.iter().enumerate() {
            by_id.entry((*k, &p.binary, &p.instr.id)).or_default().push(i);
        }
        let (mut waits, mut readers) = (vec![0; n], vec![vec![]; n]);
        for (i, (k, p)) in self.items.iter().enumerate() {
            for r in &p.instr.after {
                let at = r.section.as_ref().map_or(Some(*k), |s| self.names.iter().position(|n| *n == Some(s)));
                for &d in at.and_then(|at| by_id.get(&(at, &r.binary, &r.id))).into_iter().flatten() {
                    waits[i] += 1;
                    readers[d].push(i);
                }
            }
        }
        (waits, readers)
    }
}

/// Always takes the first instruction of a queue that waits for nothing more, from the first queue that has one.
fn merge(queues: &[Vec<usize>], mut waits: Vec<usize>, readers: &[Vec<usize>]) -> Vec<usize> {
    let n = waits.len();
    let (mut out, mut done) = (Vec::with_capacity(n), vec![false; n]);
    let mut queues: Vec<(usize, &Vec<usize>)> = queues.iter().map(|q| (0, q)).collect();
    while out.len() < n {
        for (at, q) in &mut queues {
            while q.get(*at).is_some_and(|&i| done[i]) {
                *at += 1;
            }
        }
        let heads = || queues.iter().filter_map(|(at, q)| q.get(*at).copied());
        let rest = || queues.iter().flat_map(|(at, q)| &q[*at..]).copied();
        let next = heads()
            .find(|&i| waits[i] == 0)
            .or_else(|| rest().find(|&i| !done[i] && waits[i] == 0))
            .or_else(|| heads().next()) // an after cycle (F6)
            .expect("while instructions remain, some binary has a first one");
        done[next] = true;
        out.push(next);
        for &r in &readers[next] {
            waits[r] -= 1;
        }
    }
    out
}

impl fmt::Display for System {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write_file(f, &self.topology, &self.ops, &[self.part()])
    }
}

/// The canonical text of a file.
pub(crate) fn write_file(f: &mut fmt::Formatter, topology: &Topology, ops: &[Arc<OpDef>], parts: &[Part]) -> fmt::Result {
    writeln!(f, "topology")?;
    for l in topology.to_string().lines() {
        writeln!(f, "  {l}")?;
    }
    if !ops.is_empty() {
        writeln!(f)?;
    }
    ops.iter().try_for_each(|d| writeln!(f, "op {d}"))?;
    let order = order(&topology.device, parts);
    for (k, p) in parts.iter().enumerate() {
        f.write_str("\nprogram")?;
        p.head.iter().try_for_each(|h| write!(f, " {h}"))?;
        f.write_str("\n")?;
        for s in &p.program.splits {
            writeln!(f, "  {s}")?;
        }
        for (_, i) in order.iter().filter(|o| o.0 == k) {
            f.write_str("  ")?;
            p.program.instrs[*i].write(f, 1)?;
            f.write_str("\n")?;
        }
        if !p.returns.is_empty() {
            f.write_str("  return ")?;
            crate::print::list(f, p.returns, ", ")?;
            f.write_str("\n")?;
        }
    }
    Ok(())
}

impl fmt::Display for Placed {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.write(f, 0)
    }
}

impl Placed {
    /// The name of this line, for the lines of the same program.
    pub fn at(&self) -> InstrRef {
        self.at_in(None)
    }

    /// The name of this line in a file with named programs, of which `section` is its own.
    pub fn at_in(&self, section: Option<&Name>) -> InstrRef {
        InstrRef { section: section.cloned(), binary: self.binary.clone(), id: self.instr.id.clone() }
    }

    /// The lines inside of it stand on lines of their own, two spaces further in than this one, which is at `depth`.
    fn write(&self, f: &mut fmt::Formatter, depth: usize) -> fmt::Result {
        write!(f, "{}:{}", self.binary, self.instr)?;
        let start = |f: &mut fmt::Formatter| write!(f, "\n{:1$}", "", 2 * depth + 2);
        for b in &self.instr.bodies {
            for i in in_block(self.binary.as_str(), &b.lines) {
                start(f)?;
                b.lines[i].write(f, depth + 1)?;
            }
            start(f)?;
            f.write_str("yield ")?;
            crate::print::list(f, &b.yields, ", ")?;
        }
        Ok(())
    }

    /// With the lines inside of it in canonical order.
    pub(crate) fn arranged(mut self) -> Placed {
        for b in &mut self.instr.bodies {
            let order = in_block(self.binary.as_str(), &b.lines);
            b.lines = order.into_iter().map(|i| b.lines[i].clone().arranged()).collect();
        }
        self
    }

    /// This instruction and all inside of it, which come directly after the one that they are in.
    pub fn every(&self) -> Vec<&Placed> {
        let mut all = vec![];
        self.collect(&mut all);
        all
    }

    fn collect<'a>(&'a self, all: &mut Vec<&'a Placed>) {
        all.push(self);
        self.instr.bodies.iter().flat_map(|b| &b.lines).for_each(|p| p.collect(all));
    }

    /// Reads one instruction line, without the indentation, that can also use the definitions of its file.
    pub fn read(line: &str, ops: &[Arc<OpDef>]) -> Result<Placed, ParseReason> {
        Placed::read_with(line, ops, &ops::known())
    }

    /// Like [`Placed::read`], with another table than the default one.
    pub fn read_with(line: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseReason> {
        let p = read(line, placed(known, ops)).map_err(|e| e.reason)?;
        Ok(Placed { instr: alone(p.instr)?, ..p })
    }

    /// Reads an instruction of a program with the lines inside of it, if there are any. All lines have the indentation that they have in a file,
    /// two spaces for the first one, and end with a newline. The line in an error is counted from 1.
    pub fn read_lines(text: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseError> {
        let mut r = Reader::new("", text, known)?;
        let Some(first) = r.indented() else { return Err(r.fail(1, "expected an instruction indented by two spaces")) };
        let p = r.instruction(first, ops, 1)?;
        if r.at < r.lines.len() { Err(r.fail(1, format!("this line is not inside of {}:{}", p.binary, p.instr.id))) } else { Ok(p) }
    }
}

impl std::str::FromStr for Placed {
    type Err = ParseReason;
    /// Reads one instruction line, without the indentation.
    fn from_str(line: &str) -> Result<Placed, ParseReason> {
        Placed::read(line, &[])
    }
}

/// Consumes lines from the front.
pub(crate) struct Reader<'a> {
    file: &'a str,
    lines: Vec<&'a str>,
    /// The next line (from 0).
    at: usize,
    ops: Vec<Arc<OpDef>>,
    known: &'a Instructions,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(file: &'a str, text: &'a str, known: &'a Instructions) -> Result<Reader<'a>, ParseError> {
        let mut lines: Vec<_> = text.split('\n').collect();
        let r = Reader { file, at: lines.len() - 1, lines: vec![], ops: vec![], known };
        if lines.pop() != Some("") {
            return Err(r.fail(0, "the last line does not end with a newline"));
        }
        Ok(Reader { file, lines, at: 0, ops: vec![], known })
    }

    /// The next line is not in canonical form (F1).
    fn fail(&self, column: usize, reason: impl Into<String>) -> ParseError {
        self.refuse(column, ParseReason::Form(reason.into()))
    }

    fn refuse(&self, column: usize, reason: ParseReason) -> ParseError {
        ParseError { file: self.file.to_string(), line: self.at + 1, column, reason, rule: Some(Rule::F1) }
    }

    /// The first column where the next line differs from `want`.
    fn differs(&self, want: &str) -> usize {
        let line = self.lines.get(self.at).unwrap_or(&"");
        1 + line.chars().zip(want.chars()).take_while(|(a, b)| a == b).count()
    }

    fn exact(&mut self, want: &str) -> Result<(), ParseError> {
        if self.lines.get(self.at) != Some(&want) {
            let what = if want.is_empty() { "a blank line".to_string() } else { format!("'{want}'") };
            return Err(self.fail(self.differs(want), format!("expected {what}")));
        }
        self.at += 1;
        Ok(())
    }

    /// The next line indented by two spaces, or `None` at the end of the section.
    fn indented(&self) -> Option<&'a str> {
        self.lines.get(self.at)?.strip_prefix("  ")
    }

    /// Reads `rest`, the end of the next line.
    fn line<T>(&mut self, rest: &'a str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> Result<T, ParseError> {
        let x = read(rest, item).map_err(|e| {
            let line = self.lines[self.at];
            let before = line[..line.len() - rest.len()].chars().count();
            ParseError { rule: Some(e.rule), ..self.refuse(before + e.column, e.reason) }
        })?;
        self.at += 1;
        Ok(x)
    }

    pub(crate) fn file(mut self) -> Result<SystemFile, ParseError> {
        self.exact("topology")?;
        let topology = self.topology()?;
        self.exact("")?;
        self.definitions()?;
        let (mut sections, mut firsts) = (vec![], vec![]);
        loop {
            let (first, section) = self.section()?;
            firsts.push(first);
            sections.push(section);
            if !self.next_program() {
                break;
            }
            self.at += 1; // the blank line
        }
        if self.at < self.lines.len() {
            return Err(self.fail(0, "return must be the last line"));
        }
        let file = SystemFile { topology, ops: std::mem::take(&mut self.ops), sections };
        let order = file.order();
        for (s, first) in firsts.iter().enumerate() {
            let order: Vec<_> = order.iter().filter(|o| o.0 == s).map(|o| o.1).collect();
            self.in_order(*first, &file.sections[s].program.instrs, &order)?;
        }
        Ok(file)
    }

    /// Whether these lines, of which the first is line `first`, are in the canonical order.
    fn in_order(&mut self, first: usize, lines: &[Placed], order: &[usize]) -> Result<(), ParseError> {
        let Some(k) = order.iter().enumerate().position(|(k, &i)| k != i) else { return Ok(()) };
        self.at = first + lines[..k].iter().map(|p| p.instr.height()).sum::<usize>();
        Err(self.refuse(0, ParseReason::Order { want: lines[order[k]].clone().into() }))
    }

    /// The `op` lines and the blank line after them, if there are any.
    fn definitions(&mut self) -> Result<(), ParseError> {
        while let Some(def) = self.lines.get(self.at).and_then(|l| l.strip_prefix("op ")) {
            let def = self.line(def, op_def(self.known.dtypes(), Signs::One))?;
            if let Err(e) = self.known.declare(&mut self.ops, def) {
                self.at -= 1; // back to the line of the definition
                return Err(ParseError { rule: Some(Rule::F2), ..self.refuse(0, e.into()) });
            }
        }
        if self.ops.is_empty() { Ok(()) } else { self.exact("") }
    }

    /// Whether a blank line and another program follow.
    fn next_program(&self) -> bool {
        self.lines.get(self.at) == Some(&"") && self.lines.get(self.at + 1).is_some_and(|l| l.starts_with("program"))
    }

    /// One program, and the number of its first instruction line.
    fn section(&mut self) -> Result<(usize, Section), ParseError> {
        let head = match self.lines.get(self.at).and_then(|l| l.strip_prefix("program ")) {
            Some(rest) => Some(self.line(rest, head)?),
            None => {
                self.exact("program")?;
                None
            }
        };
        let mut program = Program::default();
        while let Some(l) = self.indented().filter(|l| Split::starts(l)) {
            program.splits.push(self.line(l, Split::parse)?);
        }
        let (first, ops) = (self.at, self.ops.clone());
        let returns = loop {
            let Some(l) = self.indented() else {
                if head.is_some() && (self.at == self.lines.len() || self.next_program()) {
                    break vec![];
                }
                return Err(self.fail(1, "expected an instruction or 'return <value>' indented by two spaces"));
            };
            if let Some(v) = l.strip_prefix("return ") {
                break self.line(v, list(", ", value_name))?;
            }
            program.instrs.push(self.instruction(l, &ops, 1)?);
        };
        Ok((first, Section { head, program, returns }))
    }

    /// An instruction with the lines inside of it. `line` is the next line without its indentation, which is `depth` times two spaces.
    fn instruction(&mut self, line: &'a str, ops: &[Arc<OpDef>], depth: usize) -> Result<Placed, ParseError> {
        let mut p = self.line(line, placed(self.known, ops))?;
        if !matches!(p.instr.op.kind(), Kind::Loop { .. }) {
            return Ok(p);
        }
        let (first, indent) = (self.at, "  ".repeat(depth + 1));
        let mut lines = vec![];
        loop {
            let Some(l) = self.lines.get(self.at).and_then(|l| l.strip_prefix(&indent[..])) else {
                return Err(self.fail(1, format!("expected an instruction or 'yield <value>' inside of {}:{}, indented by {} spaces", p.binary, p.instr.id, indent.len())));
            };
            if let Some(v) = l.strip_prefix("yield ") {
                if lines.is_empty() {
                    return Err(self.fail(0, format!("there must be an instruction inside of {}:{}", p.binary, p.instr.id)));
                }
                let yields = self.line(v, list(", ", value_name))?;
                let end = self.at;
                self.in_order(first, &lines, &in_block(p.binary.as_str(), &lines))?;
                self.at = end;
                p.instr.bodies.push(Body { lines, yields });
                return Ok(p);
            }
            lines.push(self.instruction(l, ops, depth + 1)?);
        }
    }

    fn topology(&mut self) -> Result<Topology, ParseError> {
        let first = self.at;
        let mut lines = vec![];
        while let Some(l) = self.indented() {
            if let Some(at) = l.chars().position(|c| c == '#') {
                return Err(self.fail(at + 3, "comments (#) are not allowed in a system file"));
            }
            lines.push(l);
            self.at += 1;
        }
        let t = Topology::parse_with(self.file, &lines.join("\n"), self.known).map_err(|mut e| {
            e.line += first; // an error without a line (0) is reported at the 'topology' line
            if e.column > 0 {
                e.column += 2; // the indentation
            }
            e
        })?;
        // the topology reader tolerates spacing and line order; reject what is not canonical here
        let text = t.to_string();
        let mut want = text.lines();
        for (k, l) in lines.iter().enumerate() {
            let w = want.next();
            if w != Some(l) {
                self.at = first + k;
                let w = w.unwrap_or("(nothing)");
                return Err(self.refuse(self.differs(&format!("  {w}")), ParseReason::Spelling { want: w.to_string() }));
            }
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// Line, column and rule of the error.
    fn refused(text: &str) -> (usize, usize, Option<Rule>) {
        let e = System::parse("x", text).unwrap_err();
        (e.line, e.column, e.rule)
    }

    /// The topology has a reader of its own, which counts from its own first line and does not see the indentation.
    #[test_case("  level chip device\n  level node = chip × 2  nvswitch bw=900\n  levle pod\n", (4, 3); "the third line")]
    #[test_case("  level chip device\n  level node = chip × 0  nvswitch\n", (3, 23); "within a line")]
    #[test_case("  level node = chip × 2  nvswitch\n", (1, 0); "something is missing, which is on no line")]
    #[test_case("  level chip device\n  level node = chip × 2 nvswitch\n", (3, 25); "a space is missing")]
    #[test_case("  level chip device # c\n", (2, 21); "a comment")]
    fn errors_in_the_topology_are_at_their_place(lines: &str, at: (usize, usize)) {
        let (line, column, _) = refused(&format!("topology\n{lines}\nprogram\n  return x\n"));
        assert_eq!((line, column), at);
    }

    #[test]
    fn a_definition_that_is_there_already_breaks_f2() {
        let def = "op twice x{*} → {*}\n";
        assert_eq!(refused(&format!("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\n{def}{def}\n")), (6, 0, Some(Rule::F2)));
    }

    #[test_case(None, "chip:m1@15"; "in its own program")]
    #[test_case(Some("prep"), "prep/chip:m1@15"; "in a file with named programs")]
    fn a_line_has_a_name(section: Option<&str>, want: &str) {
        let p: Placed = "chip:m1@15: matmul x[tok, hidden], W[hidden, ffn] contract=hidden → y : {tok:8, ffn:16} f64 ^".parse().unwrap();
        let section = section.and_then(Name::new);
        assert_eq!(p.at_in(section.as_ref()).to_string(), want);
        assert_eq!(p.at(), p.at_in(None));
    }
}
