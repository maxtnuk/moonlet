//! System files with several programs, each on its own devices. **Provisional: the syntax may change** (`SPEC.md` 1.4).
//!
//! [`crate::System`] stays the type for a file with one unnamed program, which is what a generator normally makes. [`SystemFile`]
//! covers both: such a file is a [`SystemFile`] with one [`Section`] that has no [`Head`]. So code that knows only `System` keeps
//! working, and refuses the new files with an error instead of misreading them.

use crate::ops::{self, Instructions, Kind, OpDef};
use crate::print::list;
use crate::system::{order, write_file, Part, Program, Reader, System};
use crate::topology::{ElementId, Topology};
use crate::types::*;
use crate::verify::Levels;
use crate::ParseError;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

/// A topology and the programs that run on it: the content of one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemFile {
    pub topology: Topology,
    /// The definitions that the file brings, for all its programs. **Provisional** (SPEC 1.5).
    pub ops: Vec<Arc<OpDef>>,
    /// In the order of the file.
    pub sections: Vec<Section>,
}

/// One program of a file. The names of its values, instructions and axes mean something only within it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    /// `None` for the unnamed program, which runs on all devices of the first kind.
    pub head: Option<Head>,
    pub program: Program,
    /// `None` only if the program has a head.
    pub returns: Option<ValueName>,
}

/// `prep on cpu[0]`: the name of a program and its devices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Head {
    pub name: Name,
    pub on: Group,
}

/// `chip[1, 0..3]`: devices of one kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    pub kind: Name,
    /// Outermost first, as in the names of elements.
    pub index: Vec<Span>,
}

/// One number of a [`Group`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Span {
    /// `1`: the devices do not differ in this number, so it cannot split anything.
    One(usize),
    /// `0..3`, both ends included: a level of the program, counted from 0 within the group.
    Range(usize, usize),
}

/// The devices that a [`Group`] stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Devices {
    /// The levels of the program: the numbers written as ranges, with their counts within the group.
    pub levels: Levels,
    /// In the order of their numbers within the program: the last range changes fastest.
    pub elements: Vec<ElementId>,
    /// Where each one is in the topology, outermost first.
    pub coords: Vec<Vec<Coord>>,
}

impl SystemFile {
    /// Puts the instructions of every program in canonical order. There are no `op` lines; set [`SystemFile::ops`] to write some.
    pub fn new(topology: Topology, sections: Vec<Section>) -> SystemFile {
        let mut file = SystemFile { topology, ops: vec![], sections };
        let order = file.order();
        for (k, s) in file.sections.iter_mut().enumerate() {
            s.program.instrs = order.iter().filter(|o| o.0 == k).map(|o| s.program.instrs[o.1].clone()).collect();
        }
        file
    }

    /// Reads the text of one file. `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<SystemFile, ParseError> {
        SystemFile::parse_with(file, text, &ops::known())
    }

    /// Like [`SystemFile::parse`], with another table of instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<SystemFile, ParseError> {
        Reader::new(file, text, known)?.file()
    }

    /// The canonical order of the instructions of all programs together (SPEC 1.4), as (section, instruction). Every program is
    /// written in this order with the lines of the others left out.
    pub fn order(&self) -> Vec<(usize, usize)> {
        order(&self.topology.device, &self.parts())
    }

    /// The number of the section with this name.
    pub fn section(&self, name: &Name) -> Option<usize> {
        self.sections.iter().position(|s| s.name() == Some(name))
    }

    /// The values of a program that other programs get, and the `move` that gets each.
    pub fn sent(&self, name: &Name) -> Vec<(&ValueName, InstrRef)> {
        let mut out = vec![];
        for s in &self.sections {
            for p in &s.program.instrs {
                if let Kind::Move { x, from } = p.instr.op.kind() {
                    if from == name {
                        out.push((x, InstrRef { section: s.name().cloned(), binary: p.binary.clone(), id: p.instr.id.clone() }));
                    }
                }
            }
        }
        out
    }

    pub(crate) fn parts(&self) -> Vec<Part<'_>> {
        self.sections.iter().map(|s| Part { head: s.head.as_ref(), program: &s.program, returns: s.returns.as_ref() }).collect()
    }
}

impl From<System> for SystemFile {
    fn from(s: System) -> SystemFile {
        SystemFile { topology: s.topology, ops: s.ops, sections: vec![Section { head: None, program: s.program, returns: Some(s.returns) }] }
    }
}

impl Section {
    /// `None` for the unnamed program.
    pub fn name(&self) -> Option<&Name> {
        self.head.as_ref().map(|h| &h.name)
    }
}

impl Group {
    /// `Err` says why the topology does not have these devices, or that they are not supported yet (GR2).
    pub fn devices(&self, t: &Topology) -> Result<Devices, String> {
        let (all, graph) = (t.levels()?, t.graph()?);
        let first = self.kind == t.device;
        if let Some(o) = t.overrides.iter().find(|o| t.levels.iter().any(|l| l.name == o.name && (l.count != o.count || l.link.kind != o.link.kind))) {
            return Err(format!("named programs are not supported yet if groups of one level differ in size or link: level {o}"));
        }
        if let Some(l) = graph.levels.iter().find(|l| l.inherited) {
            return Err(format!("named programs are not supported yet if a level has no links of its own: {}", l.sub));
        }
        // the devices of the level lines come first, before all switches
        let have: HashSet<&ElementId> = match first {
            true => graph.elements.iter().map(|(e, _)| e).take_while(|e| e.base.as_str() == t.device.as_str()).collect(),
            false => graph.elements.iter().filter(|(e, k)| e.base.as_str() == self.kind.as_str() && k.as_str() == "device").map(|(e, _)| e).collect(),
        };
        let Some(numbers) = have.iter().next().map(|e| e.index.len()) else {
            return Err(format!("{} is not a kind of device; the topology says so with 'element {}[…] device'", self.kind, self.kind));
        };
        let depth = all.levels.len();
        if self.index.len() != numbers || numbers > depth {
            return Err(format!("a {} has {numbers} numbers, at most {depth} are supported, found {}: {self}", self.kind, self.index.len()));
        }
        // The numbers have the names of the levels; the innermost one that of the kind. The links are those of the levels, which is
        // right only for the first kind. The verifier refuses communication within the others (MV5)
        let mut levels = all.levels;
        levels.truncate(numbers);
        if let Some(l) = levels.get_mut(depth - 1) {
            l.name = self.kind.clone();
        }
        if levels.iter().enumerate().any(|(i, l)| levels[..i].iter().any(|k| k.name == l.name)) {
            return Err(format!("the kind {} has the name of a level", self.kind));
        }
        let mut addresses = vec![vec![]];
        for (at, s) in self.index.iter().enumerate() {
            let (lo, hi) = s.ends();
            let last = have.iter().map(|e| e.index[at]).max().unwrap_or(0);
            if lo > hi || hi > last {
                return Err(format!("{self} must be devices of the topology, where this number is at most {last}: {s}"));
            }
            addresses = addresses.into_iter().flat_map(|a: Vec<usize>| (lo..=hi).map(move |k| [&a[..], &[k]].concat())).collect();
        }
        let base = BinaryName::new(self.kind.as_str()).expect("a name is also a binary name");
        let elements: Vec<_> = addresses.into_iter().map(|index| ElementId { base: base.clone(), index }).collect();
        if let Some(e) = elements.iter().find(|e| !have.contains(e)) {
            return Err(format!("{self} must be devices of the topology, which has no {e}"));
        }
        let coord = |(l, k): (&crate::verify::Level, &usize)| Coord { digit: Digit { level: l.name.clone(), part: None }, index: *k };
        let coords = elements.iter().map(|e| levels.iter().zip(&e.index).map(coord).collect()).collect();
        let spans = levels.into_iter().zip(&self.index);
        let levels: Vec<_> = spans.filter_map(|(l, s)| matches!(s, Span::Range(..)).then(|| crate::verify::Level { count: s.count(), ..l })).collect();
        let switches = all.switches.into_iter().filter(|s| levels.iter().any(|l| l.name == s.level)).collect();
        Ok(Devices { levels: Levels { leaf: base, levels, switches }, elements, coords })
    }
}

impl Span {
    fn ends(&self) -> (usize, usize) {
        match *self {
            Span::One(k) => (k, k),
            Span::Range(lo, hi) => (lo, hi),
        }
    }

    /// Only for a range that does not end before it starts.
    fn count(&self) -> usize {
        let (lo, hi) = self.ends();
        hi - lo + 1
    }
}

impl fmt::Display for SystemFile {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write_file(f, &self.topology, &self.ops, &self.parts())
    }
}

impl fmt::Display for Head {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} on {}", self.name, self.on)
    }
}

impl fmt::Display for Group {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}[", self.kind)?;
        list(f, &self.index, ", ")?;
        f.write_str("]")
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Span::One(k) => write!(f, "{k}"),
            Span::Range(lo, hi) => write!(f, "{lo}..{hi}"),
        }
    }
}
