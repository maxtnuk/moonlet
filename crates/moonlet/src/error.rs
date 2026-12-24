//! The errors of this crate. A variant stands for what a caller could do about it, and its text is for people.
//!
//! An error whose text already contains that of another one does not give it as its [`source`](std::error::Error::source), so a
//! chain of errors never says anything twice.
//!
//! Broken rules are not errors but results: [`crate::verify::SystemFinding`].

use crate::ir::decimal::Decimal;
use crate::ops::{Attr, AttrKind};
use crate::rule::Rule;
use crate::system::Placed;
use crate::topology::{ElementId, LevelLine};
use crate::types::{InstrRef, Name, ValueName};
use thiserror::Error;

/// A read error: where, and why.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{file}:{line}:{} {reason}", if *.column > 0 { format!("{}:", .column) } else { String::new() })]
pub struct ParseError {
    pub file: String,
    /// From 1. 0 if no single line is to blame, for example when two lines of a topology do not fit together.
    pub line: usize,
    /// From 1, counted in characters. 0 if the error is about the whole line, or there is no line.
    pub column: usize,
    pub reason: ParseReason,
    /// The rule of `SPEC.md` that is broken. `None` for text that no rule covers, such as device programs.
    pub rule: Option<Rule>,
}

/// Why text cannot be read, without the place.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ParseReason {
    /// The text does not have the form that is expected at this place.
    #[error("{0}")]
    Form(String),
    /// Another instruction comes first in canonical order. Printing the program puts them in order.
    #[error("canonical order has {}:{} here (SPEC 1.2)", .want.binary, .want.instr.id)]
    Order { want: Box<Placed> },
    /// The line means the same as `want`, which is how it must be written.
    #[error("the canonical form of this line is '{want}'")]
    Spelling { want: String },
    /// [`crate::System`] holds one unnamed program. [`crate::SystemFile`] can read this file.
    #[error("the file has named programs; only a file with one unnamed program is supported here")]
    NamedPrograms,
    /// The text of an [`crate::OpDef`] that was read alone, and the column (from 1) of what is wrong.
    #[error("'{text}' is not a definition: {reason} (column {column})")]
    NotDefinition { text: String, column: usize, reason: Box<ParseReason> },
    #[error(transparent)]
    Decimal(#[from] DecimalError),
    #[error(transparent)]
    Bandwidth(#[from] BandwidthError),
    #[error(transparent)]
    DType(#[from] DTypeError),
    #[error(transparent)]
    MemoryKind(#[from] MemoryKindError),
    #[error(transparent)]
    Op(#[from] OpError),
    #[error(transparent)]
    Definition(#[from] DefinitionError),
    #[error(transparent)]
    Topology(#[from] TopologyError),
}

/// Why text is not a [`crate::Decimal`]. `text` is shortened if it is long.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DecimalError {
    #[error("expected a number such as 1e-5 or 0.5, found '{text}'")]
    Not { text: String },
    /// For an attribute that cannot be negative. The text can also be no number at all.
    #[error("expected a number that is at least 0, such as 1e-5 or 0.5, found '{text}'")]
    Negative { text: String },
    #[error("number too small: {text} would be read as 0")]
    TooSmall { text: String },
    #[error("number too large: {text}")]
    TooLarge { text: String },
}

/// Why text is not a [`crate::topology::Bandwidth`]. `text` is shortened if it is long.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum BandwidthError {
    #[error("expected a bandwidth in GB/s, written with digits and at most one point, such as 900 or 0.125, found '{text}'")]
    Not { text: String },
    #[error("a bandwidth must be above 0; if it is not known, leave out bw=")]
    Zero,
    #[error("a bandwidth has at most 9 digits after the point, which is one byte per second, found {text}")]
    TooFine { text: String },
    #[error("bandwidth too large: {text}")]
    TooLarge { text: String },
}

/// Why an element type cannot be read, or put into a table.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DTypeError {
    /// The table does not have it. `known` are the names that it has.
    #[error("unknown element type '{name}'; there are {known}. Another one has to be registered in the program that reads the file (moonlet::dtype::register)")]
    Unknown { name: String, known: String },
    #[error("'{name}' cannot be the name of an element type")]
    Name { name: String },
    /// Its [`block`](crate::DType::block) is 0.
    #[error("the groups of {name} have no cells")]
    Empty { name: String },
    /// It says that values can be added, but also that their cells share a scale.
    #[error("cells of {name} share a scale, so two values cannot be added cell by cell")]
    Adds { name: String },
    /// The name is taken.
    #[error("there is already another element type {name}")]
    Other { name: String },
}

/// Why a kind of memory cannot be read, or put into a table.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MemoryKindError {
    /// The table does not have it. `known` are the names that it has.
    #[error("unknown kind of memory '{name}'; there are {known}. Another one has to be registered in the program that reads the file (moonlet::memory::register)")]
    Unknown { name: String, known: String },
    #[error("'{name}' cannot be the name of a kind of memory")]
    Name { name: String },
    /// It is not a name, there are two of them, or the line needs it for something else.
    #[error("'{key}' cannot be a key of the kind of memory {name}")]
    Key { name: String, key: String },
    /// The name is taken.
    #[error("there is already another kind of memory {name}")]
    Other { name: String },
}

/// What is wrong with a line of an instruction, or with a question about its attributes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OpError {
    /// The table of instructions does not have it.
    #[error("unknown instruction '{name}'; define it with an 'op' line in the file, or register it in the program that reads the file (moonlet::ops::register)")]
    Unknown { name: String },
    #[error("operands or attributes do not fit the definition: {definition}")]
    Misfit { definition: String },
    /// Of an instruction whose result is `linear`.
    #[error("{key}={value} is not possible: {op} can work on parts of a sum, which would then add up to another number, so {key} has to be finite")]
    Infinite { op: &'static str, key: &'static str, value: Decimal },
    #[error("{op} has no attribute '{key}'")]
    NoAttribute { op: &'static str, key: String },
    #[error("{op} has no op=")]
    NoReduceOp { op: &'static str },
    /// The instruction has no attribute with this name that can have this value.
    #[error("{op} has no attribute '{key}' that can be {value}")]
    CannotBe { op: &'static str, key: String, value: Box<Attr> },
    /// The attribute is there, but it is not of the kind asked for.
    #[error("{key}={value} is not {}", .want.asked())]
    Not { key: String, value: Box<Attr>, want: AttrKind },
}

/// Why an instruction cannot be defined, or put into a table.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DefinitionError {
    #[error("'{name}' cannot be the name of an instruction")]
    Name { name: &'static str },
    #[error("{name} must have operands and results")]
    Empty { name: &'static str },
    #[error("two attributes of {name} have the same name")]
    SameAttributes { name: &'static str },
    #[error("{name} cannot have an attribute of the kind {kind:?}, which only load, send and move have")]
    Reserved { name: &'static str, kind: AttrKind },
    /// The name is taken. `known` is what has it, and `code` whether that does more than its text says.
    #[error("{name} already has another definition here: {known}{}", if *.code { ", with code" } else { "" })]
    Other { name: &'static str, known: String, code: bool },
    #[error("{name} is defined twice")]
    Twice { name: &'static str },
    #[error("{name} is not a compute instruction with a definition, so no file can define it")]
    NotDefinable { name: &'static str },
    /// The parts of the definition contradict each other. `key` is the axis, number or operand it is about; `*` for the other axes.
    #[error("{reason}")]
    Contradiction { key: String, reason: String },
}

/// Why the lines of a topology do not fit together, or do not have what is asked for.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TopologyError {
    #[error("missing line 'level <name> device'")]
    NoDevice,
    #[error("no level groups the devices")]
    NoLevels,
    #[error("level {level} does not join the others in a single chain")]
    NotChain { level: Name },
    /// `left` is one of the level lines that remain.
    #[error("no level groups {below}, but level lines remain: {left}")]
    Ungrouped { below: Name, left: String },
    #[error("two levels group {below}")]
    GroupedTwice { below: Name },
    /// `line` names a level that does not exist.
    #[error("no level {level}: {line}")]
    NoLevel { level: Name, line: String },
    /// `line` does not fit the others.
    #[error("{reason}: {line}")]
    Line { reason: String, line: String },
    #[error("element {element} appears twice")]
    ElementTwice { element: ElementId },
    #[error("link kind {kind} is also the name of an element")]
    LinkIsElement { kind: String },
    /// `edge` joins devices in the place of the links of a level, with the same kind. `line` is an example of how to write that
    /// the devices of the level are joined evenly.
    #[error(
        "{edge} joins devices with {}, the links of level {} that are replaced, so it could not be told from links that join all of them evenly. \
         If the devices of a {} are joined in a ring, a line or all with all, write ring, line or full at the end of the level line, as in '{line}', and leave out these edge lines",
        .line.link.kind, .line.name, .line.name
    )]
    Uneven { edge: String, line: Box<LevelLine> },
    /// No links connect the two elements.
    #[error("no path from {from} to {to}")]
    NoPath { from: String, to: String },
}

/// Why a [`crate::Group`] does not stand for devices of a topology.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum GroupError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// Not supported yet.
    #[error("named programs are not supported yet if groups of one level differ in size or link: level {line}")]
    Uneven { line: String },
    /// Not supported yet.
    #[error("named programs are not supported yet if a level has no links of its own: {level}")]
    Inherited { level: Name },
    /// Not supported yet: several programs can use a memory at the same time.
    #[error("named programs are not supported yet if the topology has memory lines: {line}")]
    Memories { line: String },
    #[error("{kind} is not a kind of device; the topology says so with 'element {kind}[…] device'")]
    NotDevices { kind: Name },
    #[error("a {kind} has {numbers} numbers, at most {most} are supported, found {found}: {group}")]
    Numbers { kind: Name, numbers: usize, most: usize, found: usize, group: String },
    #[error("the kind {kind} has the name of a level")]
    NameOfLevel { kind: Name },
    /// `last` is the largest number that the topology has at the place of `numbers`.
    #[error("{group} must be devices of the topology, where this number is at most {last}: {numbers}")]
    Outside { group: String, last: usize, numbers: String },
    #[error("{group} must be devices of the topology, which has no {element}")]
    NoElement { group: String, element: ElementId },
}

/// Why loops cannot be written out ([`crate::unroll`]).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum UnrollError {
    #[error("without loops, several instructions would have the name {line}; put the round of the loop into the name, as in e1@l")]
    Line { line: Box<InstrRef> },
    #[error("without loops, several instructions would make {value}; put the round of the loop into the name, as in x@l")]
    Value { value: Box<ValueName> },
    #[error("without loops, the returned values {first} and {second} would be one value with one name; return only one of them")]
    Returned { first: Box<ValueName>, second: Box<ValueName> },
    #[error("without loops, the program would have more than {most} instructions")]
    TooLong { most: usize },
    /// A loop whose rounds make pieces.
    #[error("the rounds of {line} make pieces of a value, and no instruction could cut and join them if each round had lines of its own")]
    Pieces { line: Box<InstrRef> },
    /// Only in a program that has violations.
    #[error("{line} does not have the lines of one round")]
    Body { line: Box<InstrRef> },
}

/// Why nobody can say what is in the memories during every line ([`crate::verify::Filled`]).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum FilledError {
    #[error(transparent)]
    Group(#[from] GroupError),
    #[error("{at}: {reason}")]
    Line { at: Box<InstrRef>, reason: String },
    /// The rounds overlap, so no step has only one line.
    #[error("{at}: the rounds of this loop overlap, and what is there during every line can only be told if they do not. Leave out ahead=")]
    Ahead { at: Box<InstrRef> },
}

impl AttrKind {
    fn asked(self) -> &'static str {
        match self {
            AttrKind::Axis => "one axis",
            AttrKind::Axes => "a list of axes",
            AttrKind::Number => "a number",
            AttrKind::Decimal => "a decimal number",
            AttrKind::NewAxis => "a new axis",
            _ => "of the kind asked for",
        }
    }
}

impl OpError {
    /// The attribute `key` is `value`, and not what was asked for.
    pub(crate) fn not(key: &str, value: &Attr, want: AttrKind) -> OpError {
        OpError::Not { key: key.to_string(), value: value.clone().into(), want }
    }
}

impl DefinitionError {
    pub(crate) fn contradiction(key: &str, reason: String) -> DefinitionError {
        DefinitionError::Contradiction { key: key.to_string(), reason }
    }
}

impl TopologyError {
    /// A line that does not fit the others.
    pub(crate) fn line(reason: impl Into<String>, line: &impl std::fmt::Display) -> TopologyError {
        TopologyError::Line { reason: reason.into(), line: line.to_string() }
    }
}
