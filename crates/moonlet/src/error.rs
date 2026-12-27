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
use crate::types::{Digit, InstrRef, Name, ValueName};
use crate::text::code::code;
use crate::text::counted::counted;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{file}:{line}:{} {reason}", if *.column > 0 { format!("{}:", .column) } else { String::new() })]
pub struct ParseError {
    pub file: String,
    /// From 1. 0 if no single line is to blame, for example when two lines of a topology do not fit together.
    pub line: usize,
    /// From 1, counted in characters. 0 if the error is about the whole line, or there is no line.
    pub column: usize,
    pub reason: ParseReason,
    /// The rule of `SPEC.md` or `SPEC-PROVISIONAL.md` that is broken. `None` for text that no rule covers, such as device programs.
    pub rule: Option<Rule>,
}

fn in_place_of(dtype: &str) -> String {
    let same = match dtype {
        "bfloat16" => "bf16",
        "float16" | "half" => "f16",
        "float32" | "float" => "f32",
        "float64" | "double" => "f64",
        "int32" => "i32",
        "int64" | "long" => "i64",
        _ => return "write one of these. Another one has to be registered in the program that reads the file (`moonlet::dtype::register`)".to_string(),
    };
    format!("write `{same}`, as `{dtype}` is called here")
}

/// With the lines inside of a loop.
fn block(line: usize, p: &Placed) -> String {
    match p.instr.height() {
        1 => format!("line {line}"),
        n => format!("lines {line} to {}", line + n - 1),
    }
}

/// Without the place.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ParseReason {
    #[error("{0}")]
    Form(String),
    /// `help` is a line of its own that says what to write instead.
    #[error("{what}\n    help: {help}")]
    Instead { what: String, help: String },
    /// Printing the program puts the lines in order.
    #[error("`{}:{}` (line {line}) has to stand here in the canonical order (SPEC 1.2)\n    help: move {} here", .want.binary, .want.instr.id, block(*.line, .want))]
    Order { want: Box<Placed>, line: usize },
    /// It means the same, but there is one way to write it.
    #[error("the canonical form of this line is `{want}`")]
    Spelling { want: String },
    /// [`crate::System`] holds one unnamed program. [`crate::SystemFile`] can read this file.
    #[error("the file has named programs; only a file with one unnamed program is supported here")]
    NamedPrograms,
    #[error("`{text}` is not a definition: {reason} (column {column})")]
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

/// `text` is shortened if it is long.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DecimalError {
    #[error("expected a number such as 1e-5 or 0.5, found {}", code(.text))]
    Not { text: String },
    /// For an attribute that cannot be negative. The text can also be no number at all.
    #[error("expected a number that is at least 0, such as 1e-5 or 0.5, found {}", code(.text))]
    Negative { text: String },
    #[error("number too small: `{text}` would be read as 0")]
    TooSmall { text: String },
    #[error("number too large: `{text}`")]
    TooLarge { text: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum BandwidthError {
    #[error("expected a bandwidth in GB/s, written with digits and at most one point, such as 900 or 0.125, found {}", code(.text))]
    Not { text: String },
    #[error("a bandwidth must be above 0; if it is not known, leave out `bw=`")]
    Zero,
    #[error("a bandwidth has at most 9 digits after the point, which is one byte per second, found `{text}`")]
    TooFine { text: String },
    #[error("bandwidth too large: `{text}`")]
    TooLarge { text: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DTypeError {
    /// `known` are the names that the table has.
    #[error("unknown element type `{name}`; there are {known}\n    help: {}", in_place_of(.name))]
    Unknown { name: String, known: String },
    #[error("`{name}` cannot be the name of an element type")]
    Name { name: String },
    /// Its [`block_size`](crate::DType::block_size) is 0.
    #[error("the groups of `{name}` have no cells")]
    Empty { name: String },
    #[error("cells of `{name}` share a scale, so two values cannot be added cell by cell")]
    AdditionWithSharedScale { name: String },
    #[error("there is already another element type `{name}`")]
    Other { name: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MemoryKindError {
    /// `known` are the names that the table has.
    #[error("unknown kind of memory `{name}`; there are {known}. Another one has to be registered in the program that reads the file (`moonlet::memory::register`)")]
    Unknown { name: String, known: String },
    #[error("`{name}` cannot be the name of a kind of memory")]
    Name { name: String },
    /// It is not a name, there are two of them, or the line needs it for something else.
    #[error("`{key}` cannot be a key of the kind of memory `{name}`")]
    Key { name: String, key: String },
    #[error("there is already another kind of memory `{name}`")]
    Other { name: String },
}

/// Why an instruction cannot be read or built, or why a question about its attributes has no answer.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OpError {
    #[error("unknown instruction `{name}`; define it with an `op` line in the file, or register it in the program that reads the file (`moonlet::ops::register`)")]
    Unknown { name: String },
    #[error("operands or attributes do not fit the definition: {definition}")]
    Misfit { definition: String },
    /// Of an instruction whose result is `linear`.
    #[error("`{key}={value}` is not possible: `{op}` can work on parts of a sum, which would then add up to another number, so `{key}` has to be finite")]
    Infinite { op: &'static str, key: &'static str, value: Decimal },
    #[error("`{op}` has no attribute `{key}`")]
    NoAttribute { op: &'static str, key: String },
    #[error("`{op}` has no `op=`")]
    NoReduceOp { op: &'static str },
    #[error("`{op}` has no attribute `{key}` that can be `{value}`")]
    CannotBe { op: &'static str, key: String, value: Box<Attr> },
    #[error("`{key}={value}` is not {}", .want.asked())]
    Not { key: String, value: Box<Attr>, want: AttrKind },
}

/// Why an instruction cannot be defined, or cannot be put into a table.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DefinitionError {
    #[error("`{name}` cannot be the name of an instruction")]
    Name { name: &'static str },
    #[error("`{name}` must have operands and results")]
    Empty { name: &'static str },
    #[error("two attributes of `{name}` have the same name")]
    SameAttributes { name: &'static str },
    #[error("`{name}` cannot have an attribute of the kind `{kind:?}`, which only `load`, `send` and `move` have")]
    Reserved { name: &'static str, kind: AttrKind },
    /// The name is taken. `known` is what has it, and `code` whether that does more than its text says.
    #[error("`{name}` already has another definition here: `{known}`{}", if *.code { ", with code" } else { "" })]
    Other { name: &'static str, known: String, code: bool },
    #[error("`{name}` is defined twice")]
    Twice { name: &'static str },
    #[error("`{name}` is not a compute instruction with a definition, so no file can define it")]
    NotDefinable { name: &'static str },
    /// The parts of the definition contradict each other. `key` is the axis, number or operand it is about; `*` for the other axes.
    #[error("{reason}")]
    Contradiction { key: String, reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TopologyError {
    #[error("missing line `level <name> device`")]
    NoDevice,
    #[error("no level groups the devices")]
    NoLevels,
    #[error("level `{level}` does not join the others in a single chain")]
    NotChain { level: Name },
    /// `left` is one of the level lines that remain.
    #[error("no level groups `{below}`, but level lines remain: {left}")]
    Ungrouped { below: Name, left: String },
    #[error("two levels group `{below}`")]
    GroupedTwice { below: Name },
    #[error("no level `{level}`: `{line}`")]
    NoLevel { level: Name, line: String },
    #[error("{reason}: `{line}`")]
    Line { reason: String, line: String },
    #[error("element `{element}` appears twice")]
    ElementTwice { element: ElementId },
    #[error("link kind `{kind}` is also the name of an element")]
    LinkIsElement { kind: String },
    /// `edge` joins devices in the place of the links of a level, with the same kind. `line` is an example of how to write that
    /// the devices of the level are joined evenly.
    #[error(
        "`{edge}` joins devices with `{}`, the links of level `{}` that are replaced, so it could not be told from links that join all of them evenly. \
         If the devices of a `{}` are joined in a ring, a line or all with all, write `ring`, `line` or `full` at the end of the level line, as in `{line}`, and leave out these edge lines",
        .line.link.kind, .line.name, .line.name
    )]
    Uneven { edge: String, line: Box<LevelLine> },
    #[error("no path from `{from}` to `{to}`")]
    NoPath { from: String, to: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum GroupError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("named programs are not supported yet if groups of one level differ in size or link: `level {line}`")]
    Uneven { line: String },
    #[error("named programs are not supported yet if a level has no links of its own: `{level}`")]
    Inherited { level: Name },
    #[error("named programs are not supported yet if the topology has memory lines: `{line}`")]
    Memories { line: String },
    #[error("`{kind}` is not a kind of device; the topology says so with `element {kind}[…] device`")]
    NotDevices { kind: Name },
    #[error("a `{kind}` has {}, at most {most} are supported, found {found}: `{group}`", counted(*.numbers, "number"))]
    Numbers { kind: Name, numbers: usize, most: usize, found: usize, group: String },
    #[error("the kind `{kind}` has the name of a level")]
    NameOfLevel { kind: Name },
    /// `last` is the largest number at the place of `numbers`.
    #[error("`{group}` must be devices of the topology, where this number is at most {last}: `{numbers}`")]
    Outside { group: String, last: usize, numbers: String },
    #[error("{group} must be devices of the topology, which has no `{element}`")]
    NoElement { group: String, element: ElementId },
}

/// Why it cannot be said which devices of a line communicate ([`Levels::peers`](crate::verify::Levels::peers)). The verifier reports most of these as broken rules.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PeersError {
    #[error("digit `{digit}` is not in the topology")]
    NoDigit { digit: Digit },
    #[error("`{digit}` has no device {index}")]
    NoDevice { digit: Digit, index: usize },
    #[error("root `{root}` is outside the group")]
    NoRoot { root: usize },
}

/// See [`crate::unroll`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum UnrollError {
    #[error("without loops, several instructions would have the name `{line}`; put the round of the loop into the name, as in `e1@l`")]
    Line { line: Box<InstrRef> },
    #[error("without loops, several instructions would make `{value}`; put the round of the loop into the name, as in `x@l`")]
    Value { value: Box<ValueName> },
    #[error("without loops, the returned values `{first}` and `{second}` would be one value with one name; return only one of them")]
    Returned { first: Box<ValueName>, second: Box<ValueName> },
    #[error("without loops, the program would have more than {most} instructions")]
    TooLong { most: usize },
    #[error("the rounds of `{line}` make pieces of a value, and no instruction could cut and join them if each round had lines of its own")]
    Pieces { line: Box<InstrRef> },
    /// Only in a program that has violations.
    #[error("`{line}` does not have the lines of one round")]
    Body { line: Box<InstrRef> },
}

/// See [`crate::verify::Filled`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum FilledError {
    #[error(transparent)]
    Group(#[from] GroupError),
    #[error("{at}: {reason}")]
    Line { at: Box<InstrRef>, reason: String },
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
    pub(crate) fn line(reason: impl Into<String>, line: &impl std::fmt::Display) -> TopologyError {
        TopologyError::Line { reason: reason.into(), line: line.to_string() }
    }
}
