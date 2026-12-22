//! System IR: topology and program in one file (grammar in `SPEC.md` 1.2). Files with several programs are in [`crate::sections`].
//!
//! Reading is strict: one space or one line out of canonical form is an error, so text that parses prints back byte for byte.
//! Only a [`Decimal`](crate::Decimal) can be written in several ways.
//! Binaries without instructions are not written; the topology says which exist ([`crate::topology::Graph::binaries`]).

mod split;

pub use split::Split;

use crate::error::{ParseError, ParseReason, TopologyError};
use crate::ops::{self, Instructions, OpDef};
use crate::parse::{head, op_def, placed, read, value_name, Fail};
use crate::rule::Rule;
use crate::sections::{Head, Section, SystemFile};
use crate::topology::Topology;
use crate::types::*;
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
    /// The final output.
    pub returns: ValueName,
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
    pub fn new(topology: Topology, mut program: Program, returns: ValueName) -> System {
        let order = program.order(&topology.device);
        program.instrs = order.into_iter().map(|i| program.instrs[i].clone()).collect();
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
            Ok([Section { head: None, program, returns: Some(returns) }]) => Ok(System { topology, ops, program, returns }),
            _ => {
                Err(ParseError { file: file.to_string(), line, column: 0, reason: ParseReason::NamedPrograms, rule: None })
            }
        }
    }

    pub(crate) fn part(&self) -> Part<'_> {
        Part { head: None, program: &self.program, returns: Some(&self.returns) }
    }
}

/// One program of a file, whichever type holds it.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub(crate) head: Option<&'a Head>,
    pub(crate) program: &'a Program,
    pub(crate) returns: Option<&'a ValueName>,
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
        order(leaf, &[Part { head: None, program: self, returns: None }]).into_iter().map(|(_, i)| i).collect()
    }
}

/// The canonical order of all programs of a file together, as (program, instruction). `device` is the kind of device of an unnamed program.
pub(crate) fn order(device: &Name, parts: &[Part]) -> Vec<(usize, usize)> {
    let all = Lines {
        items: parts.iter().enumerate().flat_map(|(k, p)| p.program.instrs.iter().map(move |i| (k, i))).collect(),
        leaves: parts.iter().map(|p| p.head.map_or(device, |h| &h.on.kind)).collect(),
        names: parts.iter().map(|p| p.name()).collect(),
    };
    // If the order within a binary contradicts after, one pass corrects it, but only a second pass from the corrected
    // order gives an order that stays fixed when repeated. If nothing contradicts, the first pass changes nothing.
    let once = all.merge(&(0..all.items.len()).collect::<Vec<_>>());
    let starts: Vec<usize> = parts.iter().scan(0, |at, p| Some(std::mem::replace(at, *at + p.program.instrs.len()))).collect();
    all.merge(&once).into_iter().map(|i| (all.items[i].0, i - starts[all.items[i].0])).collect()
}

/// The instructions of all programs of a file, one program after the other.
struct Lines<'a> {
    /// (program, instruction)
    items: Vec<(usize, &'a Placed)>,
    /// The binary that computes, per program.
    leaves: Vec<&'a Name>,
    names: Vec<Option<&'a Name>>,
}

impl Lines<'_> {
    fn merge(&self, seq: &[usize]) -> Vec<usize> {
        let n = self.items.len();
        let mut by_id: HashMap<(usize, &BinaryName, &InstrId), Vec<usize>> = HashMap::new();
        // leaf last, then in the order of the programs, then by name
        let mut queues: BTreeMap<(bool, usize, &BinaryName), Vec<usize>> = BTreeMap::new();
        for &i in seq {
            let (k, p) = self.items[i];
            by_id.entry((k, &p.binary, &p.instr.id)).or_default().push(i);
            queues.entry((p.binary.as_str() == self.leaves[k].as_str(), k, &p.binary)).or_default().push(i);
        }
        // number of dependencies not written yet; an after naming a missing instruction (F5) is not waited for
        let mut waits = vec![0usize; n];
        let mut readers = vec![vec![]; n];
        for &i in seq {
            let (k, p) = self.items[i];
            for r in &p.instr.after {
                let at = r.section.as_ref().map_or(Some(k), |s| self.names.iter().position(|n| *n == Some(s)));
                for &d in at.and_then(|at| by_id.get(&(at, &r.binary, &r.id))).into_iter().flatten() {
                    waits[i] += 1;
                    readers[d].push(i);
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut done = vec![false; n];
        let mut queues: Vec<(usize, Vec<usize>)> = queues.into_values().map(|q| (0, q)).collect();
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
            writeln!(f, "  {}", p.program.instrs[*i])?;
        }
        p.returns.iter().try_for_each(|v| writeln!(f, "  return {v}"))?;
    }
    Ok(())
}

impl fmt::Display for Placed {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}:{}", self.binary, self.instr)
    }
}

impl Placed {
    /// Reads one instruction line, without the indentation, that can also use the definitions of its file.
    pub fn read(line: &str, ops: &[Arc<OpDef>]) -> Result<Placed, ParseReason> {
        Placed::read_with(line, ops, &ops::known())
    }

    /// Like [`Placed::read`], with another table than the default one.
    pub fn read_with(line: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseReason> {
        read(line, placed(known, ops)).map_err(|e| e.reason)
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
            if let Some(k) = order.iter().enumerate().position(|(k, &i)| k != i) {
                self.at = first + k;
                let want = &file.sections[s].program.instrs[order[k]];
                return Err(self.refuse(0, ParseReason::Order { want: want.clone().into() }));
            }
        }
        Ok(file)
    }

    /// The `op` lines and the blank line after them, if there are any.
    fn definitions(&mut self) -> Result<(), ParseError> {
        while let Some(def) = self.lines.get(self.at).and_then(|l| l.strip_prefix("op ")) {
            let def = self.line(def, op_def(self.known.dtypes()))?;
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
                    break None;
                }
                return Err(self.fail(1, "expected an instruction or 'return <value>' indented by two spaces"));
            };
            if let Some(v) = l.strip_prefix("return ") {
                break Some(self.line(v, value_name)?);
            }
            program.instrs.push(self.line(l, placed(self.known, &ops))?);
        };
        Ok((first, Section { head, program, returns }))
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
        let t = Topology::parse(self.file, &lines.join("\n")).map_err(|mut e| {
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
