//! What an instruction answers about itself. All other code knows instructions only through these traits.

use super::{keep, Axes, ForTools, Op, OpDef};
use crate::error::DefinitionError;
use crate::rule::Rule;
use crate::types::{BinaryName, Carry, Coord, Digit, FileAxis, Hop, Name, Rounds, Type, ValueName};
use crate::verify::{Expected, Levels, Line, Transfer};
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

/// An instruction, of which every line that uses it is an [`Op`].
///
/// Most compute instructions need no implementation of their own: an [`OpDef`] is one line of text. Implement this trait, and
/// [`Collective`], for what an [`OpDef`] cannot say. [`register`](super::register) makes it known.
///
/// It must not have a state that changes, such as a counter behind a lock: many threads can ask the same one, and must get the same answers.
pub trait Instruction: Send + Sync {
    /// The name, and how a line is written.
    fn syntax(&self) -> &Syntax;

    /// The name.
    fn name(&self) -> &'static str {
        self.syntax().name
    }

    /// Who does the work: `Kind::Compute` or `Kind::Collective(self)`.
    fn kind<'a>(&'a self, op: &'a Op) -> Kind<'a>;

    /// The state that the result must have if the values read have the types `inputs`, as on the lines that make them. Reports
    /// what is wrong with [`Transfer::bad`]; `None` if no result can be stated. Results after the first go to [`Transfer::more`].
    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected>;

    /// The rule of `SPEC.md` to report if a result is not as [`transfer`](Instruction::transfer) says.
    fn output_rule(&self) -> Rule {
        Rule::OP2
    }

    /// The definition, for an instruction that consists of nothing else. Two instructions of one name are the same if their
    /// definitions are, so a file may repeat the definition in an `op` line.
    fn definition(&self) -> Option<&OpDef> {
        None
    }

    /// What tools want to know besides. The verifier does not ask.
    fn for_tools(&self) -> ForTools {
        ForTools::default()
    }
}

/// Who does the work of a line. Tools distinguish these six, and nothing else about an instruction.
///
/// `load`, `send`, `move` and `loop` are not open to others, because they belong to the structure of a program and not to what is computed.
/// `load` is where values enter it. The two ends of a `send` do different things, so a device program writes them as two
/// instructions, `send` and `recv`. `move` joins two programs, which have rules of their own (SPEC 3.7). `loop` has
/// lines inside of it. Any other exchange between devices is a [`Collective`], whatever each device sends in it.
pub enum Kind<'a> {
    /// Reads a value from outside. If `file` is not empty, only one entry of some of its axes ([`Instr::loaded`](crate::Instr::loaded)). If `at` is
    /// not empty, only that device reads it.
    Load { source: &'a ValueName, file: &'a [FileAxis], at: &'a [Coord] },
    /// Every device by itself, from values that it holds.
    Compute,
    /// The devices of a group together.
    Collective(&'a dyn Collective),
    /// From one group to another. One [`Hop`] per digit whose coordinate changes.
    Send { x: &'a ValueName, hops: &'a [Hop] },
    /// Gets the value `x` of another program of the file, and splits it as the output type says. **Provisional** (SPEC 1.4).
    Move { x: &'a ValueName, from: &'a Name },
    /// Does the lines of its [`Body`](crate::Body) several times. **Provisional** (SPEC 1.7). [`crate::unroll`] writes them out.
    Loop { rounds: &'a Rounds, carry: &'a [Carry] },
}

/// What only instructions that several devices do together answer. What the devices send to each other is not said here but
/// where it is executed: `moonlet_runtime::Exchange`.
pub trait Collective: Send + Sync {
    /// The devices that do a line together, from the types of the values read and of the result.
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], out: &Type) -> Party<'a>;

    /// The number, within the group, of the only device that has the value read. `None` if all do. Device programs cannot be made
    /// yet from a line that has one.
    fn root(&self, _: &Op) -> Option<usize> {
        None
    }

    /// The binaries that can execute the line (L5): without another answer, the link of the level that `group=` names.
    fn binaries<'a>(&self, op: &Op, levels: &'a Levels) -> Vec<&'a BinaryName> {
        op.level().and_then(|l| levels.level(l)).map(|l| &l.link).into_iter().collect()
    }

    /// Conditions on other lines of the program. Asked only if [`Instruction::transfer`] could state a result.
    fn check(&self, _: &Line, _: &mut Transfer) {}

    /// Conditions on the topology. All levels that the line names exist.
    fn check_topology(&self, _: &Line, _: &mut Transfer) {}
}

/// The devices that do a line together.
pub enum Party<'a> {
    /// Those that differ only in these digits.
    Digits(Vec<Digit>),
    /// The same, and every device of the group has one piece of an axis that is split over these digits, in this order. If the line has
    /// `order=`, that says which device has piece k; otherwise it must be device k.
    Pieces(Vec<Digit>),
    /// Within `level`, those whose numbers are in one of the `sets`. A device in none of them is alone. `partial` are the
    /// digits of the level over which the value is a partial sum.
    Stage { level: &'a Name, sets: &'a [Vec<usize>], partial: Vec<Digit> },
}

/// How a line is written: `<name> <operands> <attributes>`. Reading, printing and comparing need nothing else.
///
/// ```
/// use moonlet::ops::{AttrKind, Syntax};
///
/// let s = Syntax::names("reduce_scatter", 1).attr("group", AttrKind::Level).attr("axis", AttrKind::Axis);
/// assert_eq!(s.to_string(), "reduce_scatter <value> group=<level> axis=<axis>");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Syntax {
    pub(crate) name: &'static str,
    pub(crate) operands: usize,
    /// There can be more operands than that.
    pub(crate) more: bool,
    /// Operands are written without axes.
    pub(crate) bare: bool,
    /// In the order of the text.
    pub(crate) attrs: Vec<AttrDef>,
    pub(crate) results: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AttrDef {
    /// Empty if the text has only the value.
    pub(crate) key: &'static str,
    /// What precedes the value in the text: ` over=`.
    pub(crate) text: &'static str,
    pub(crate) kind: AttrKind,
    /// The rule to report if it cannot be read, in the place of the usual one.
    pub(crate) rule: Option<Rule>,
}

/// Where a `load` gets its value from.
pub(crate) const FROM_OUTSIDE: &str = " ← ext";

/// What an attribute can be. Each kind is one variant of [`Attr`](super::Attr), where there are examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttrKind {
    Axis,
    Axes,
    NewAxis,
    /// A whole number, from 0.
    Number,
    /// A number from 0 that need not be whole: `eps=1e-5`.
    Decimal,
    /// Only in `pad`.
    Resize,
    /// Only in `rename`.
    Renaming,
    /// Only in `unflatten`.
    Unflatten,
    /// Only in `flatten`.
    Flatten,
    /// Only in `cut`.
    Cut,
    /// Only in `join`.
    Join,
    /// A whole level: `group=chip`.
    Level,
    /// A level, or a stage within one: `group=chip[{0 1}{2 3}]`.
    LevelOrStage,
    Order,
    ReduceOp,
    /// In which order a sum is made: `order=[[0 1] [2 3]]`, or `order=any`.
    ReduceOrder,
    /// The axes of a file, and where the value comes from. Only in `load`.
    File,
    /// Only in `load`.
    Coords,
    /// Only in `send`.
    Hops,
    /// Only in `move`.
    Program,
    /// Only in `loop`.
    Rounds,
    /// Only in `loop`.
    Carry,
}

impl Syntax {
    /// `operands` values, written with their axes: `x[tok, hidden/chip]`.
    pub fn values(name: &str, operands: usize) -> Syntax {
        Syntax { name: keep(name), operands, more: false, bare: false, attrs: vec![], results: 1 }
    }

    /// `operands` values, of which only the names are written. The line reads them as this device holds them, which is usual for communication.
    pub fn names(name: &str, operands: usize) -> Syntax {
        Syntax { bare: true, ..Syntax::values(name, operands) }
    }

    /// Allows more operands than that, such as two or more for `join`.
    ///
    /// ```
    /// use moonlet::ops::{AttrKind, Syntax};
    ///
    /// let s = Syntax::values("largest_of", 2).or_more().attr("by", AttrKind::Number);
    /// assert_eq!(s.to_string(), "largest_of <value>[<axes>], <value>[<axes>], … by=<number>");
    /// ```
    pub fn or_more(self) -> Syntax {
        Syntax { more: true, ..self }
    }

    /// Whether a line can have so many operands.
    pub(crate) fn takes(&self, operands: usize) -> bool {
        operands == self.operands || self.more && operands > self.operands
    }

    /// Adds an attribute after the others: ` axis=ffn`.
    pub fn attr(self, key: &str, kind: AttrKind) -> Syntax {
        self.attr_under(None, key, kind)
    }

    /// `rule` is the one to report if the attribute cannot be read.
    pub(crate) fn attr_under(mut self, rule: Option<Rule>, key: &str, kind: AttrKind) -> Syntax {
        let text = match kind {
            AttrKind::Hops => "", // it has three keys of its own
            AttrKind::File => "",
            AttrKind::Rounds => "",
            AttrKind::Carry => " carry ",
            _ if key.is_empty() => " ",
            _ => keep(&format!(" {key}=")),
        };
        self.attrs.push(AttrDef { key: keep(key), text, kind, rule });
        self
    }

    /// A field ` key=value` that the instruction does not have, if the one that has to be here, `a`, comes right after it.
    pub(crate) fn surplus<'a>(&self, a: &AttrDef, i: &'a str) -> Option<(&'a str, &'a str)> {
        let field = i.strip_prefix(' ')?.split(' ').next()?;
        let (key, _) = field.split_once('=')?;
        let there = !a.text.trim().is_empty() && i[1 + field.len()..].starts_with(a.text);
        (there && !key.is_empty() && self.attrs.iter().all(|b| b.key != key)).then_some((key, field))
    }

    /// Changes the number of results, which is 1 without this.
    pub fn results(self, results: usize) -> Syntax {
        Syntax { results, ..self }
    }

    /// The instruction name.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// What is between the name and the rest. An attribute that comes first, as in `position axis=tok`, brings its own space.
    pub(crate) fn gap(&self) -> &'static str {
        if self.operands == 0 && self.attrs.first().is_some_and(|a| a.text.starts_with(' ')) { "" } else { " " }
    }

    /// Why this cannot be a new instruction, if so.
    pub(crate) fn refused(&self) -> Option<DefinitionError> {
        let name = self.name;
        if Name::new(name).is_none() || name == "recv" {
            return Some(DefinitionError::Name { name });
        }
        if self.results == 0 || self.operands == 0 {
            return Some(DefinitionError::Empty { name });
        }
        if self.attrs.iter().enumerate().any(|(i, a)| self.attrs[..i].iter().any(|b| b.key == a.key)) {
            return Some(DefinitionError::SameAttributes { name });
        }
        let only = |k| matches!(k, AttrKind::File | AttrKind::Coords | AttrKind::Hops | AttrKind::Program | AttrKind::Rounds | AttrKind::Carry);
        let a = self.attrs.iter().find(|a| only(a.kind))?;
        Some(DefinitionError::Reserved { name, kind: a.kind })
    }
}

/// For messages.
impl fmt::Display for Syntax {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let value = if self.bare { "<value>" } else { "<value>[<axes>]" };
        write!(f, "{}{}{}{}", self.name, self.gap(), vec![value; self.operands].join(", "), if self.more { ", …" } else { "" })?;
        self.attrs.iter().try_for_each(|a| if a.kind == AttrKind::File { write!(f, "{FROM_OUTSIDE}") } else { write!(f, "{}<{}>", a.text, format!("{:?}", a.kind).to_lowercase()) })
    }
}

/// An instruction that many lines and tables share. A clone is another reference to the same one.
#[derive(Debug, Clone)]
pub struct Def(Arc<dyn Instruction>);

/// So that tables take an instruction as it is.
impl<T: Instruction + 'static> From<T> for Def {
    fn from(def: T) -> Def {
        Def(Arc::new(def))
    }
}

/// The definition of an `op` line, which its file shares.
impl From<Arc<OpDef>> for Def {
    fn from(def: Arc<OpDef>) -> Def {
        Def(def)
    }
}

impl Deref for Def {
    type Target = dyn Instruction;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

impl PartialEq for Def {
    fn eq(&self, o: &Def) -> bool {
        Arc::ptr_eq(&self.0, &o.0) || *self.0 == *o.0
    }
}

/// Whether both have the same name and definition. In one process, and one file, there are no two that differ in anything else.
impl PartialEq for dyn Instruction + '_ {
    fn eq(&self, o: &Self) -> bool {
        self.name() == o.name() && self.definition() == o.definition()
    }
}

impl dyn Instruction + '_ {
    /// That its name cannot get another definition.
    pub(super) fn other(&self) -> DefinitionError {
        let code = self.definition().is_none_or(|d| !matches!(d.axes, Axes::Rules));
        DefinitionError::Other { name: self.name(), known: self.to_string(), code }
    }
}

/// The definition, or how a line is written if there is none.
impl fmt::Display for dyn Instruction + '_ {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.definition() {
            Some(d) => d.fmt(f),
            None => self.syntax().fmt(f),
        }
    }
}

impl fmt::Debug for dyn Instruction + '_ {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Instruction({self})")
    }
}
