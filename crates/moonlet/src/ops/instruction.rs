//! What an instruction answers about itself. All other code knows instructions only through these traits.

use super::{keep, Op, OpDef};
use crate::error::DefinitionError;
use crate::rule::Rule;
use crate::types::{BinaryName, Carry, Coord, Digit, Hop, Name, Rounds, Type, ValueName};
use crate::verify::{Expected, Levels, Line, Transfer};
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

/// An instruction, of which every line that uses it is an [`Op`].
///
/// Most compute instructions need no implementation of their own: an [`OpDef`] is one line of text. Implement this trait, and
/// [`Collective`] or [`Computation`], for what an [`OpDef`] cannot say. [`register`](super::register) makes it known.
///
/// It must not have a state that changes, such as a counter behind a lock: many threads can ask the same one, and must get the same answers.
pub trait Instruction: Send + Sync {
    /// The name, and how a line is written.
    fn syntax(&self) -> &Syntax;

    /// The name.
    fn name(&self) -> &'static str {
        self.syntax().name
    }

    /// Who does the work: `Kind::Compute(self)` or `Kind::Collective(self)`.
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

    /// Whether no number of the result is rounded, given what is read: they are only moved, picked or negated. Without another
    /// answer they are computed. [`Kind::Load`], `Send`, `Move` and `Loop` say what they do, so nobody asks them.
    ///
    /// This is about digits: `moonlet compare` leaves room for the rounding of every element type that something is computed in. It is not
    /// the same as [`cells_of`](Instruction::cells_of): `rotate_half` rounds nothing but changes signs, and `convert` keeps the
    /// cells but rounds them.
    fn exact(&self) -> bool {
        false
    }

    /// The operand (counted from 0) whose cells the result has, maybe in other places, fewer of them, converted, or with padding,
    /// if nothing else decides what is in them. `None` if they are computed, or if another operand has a say, as the ids of a `lookup`.
    ///
    /// This is about origin: numbers of rows that arrive here are still those of that operand. As for [`exact`](Instruction::exact),
    /// `load`, `send`, `move` and `loop` are not asked.
    fn cells_of(&self) -> Option<usize> {
        None
    }

    /// How to compute the same if the axis that it needs whole is split. `None` if that is not possible, or not known.
    fn in_parts(&self) -> Option<InParts> {
        None
    }
}

/// Two instructions that take the place of one whose axis is split: every device sums up something of its own piece, the partial
/// sums are reduced, and with the sum every device computes its piece of the result.
///
/// `y = rmsnorm x over=a eps=e` becomes `s = sumsq x over=a`, a reduction of `s`, and `y = rmsnorm_apply x, s over=a n=<size of a> eps=e`.
/// So the first attribute is the axis. `sum` reads the same and has only that attribute. `apply` also reads the sum, and has the
/// axis, its actual size, and then the other attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InParts {
    pub sum: &'static str,
    pub apply: &'static str,
    /// What the name of the sum ends in: `ss` for `y.ss`.
    pub suffix: &'static str,
    /// Cells that are 0, such as those that padding adds, add nothing to the sum and are 0 in the result.
    pub zeros: bool,
}

/// Who does the work of a line. Tools distinguish these six, and nothing else about an instruction.
///
/// `load`, `send`, `move` and `loop` are not open to others, because they belong to the structure of a program and not to what is computed.
/// `load` is where values enter it. The two ends of a `send` do different things, so a device program writes them as two
/// instructions, `send` and `recv`. `move` joins two programs, which have rules of their own (SPEC 3.7). `loop` has
/// lines inside of it. Any other exchange between devices is a [`Collective`], whatever each device sends in it.
pub enum Kind<'a> {
    /// Reads a value from outside. If `at` is not empty, only that device reads it.
    Load { source: &'a ValueName, at: &'a [Coord] },
    /// Every device by itself, from values that it holds.
    Compute(&'a dyn Computation),
    /// The devices of a group together.
    Collective(&'a dyn Collective),
    /// From one group to another. One [`Hop`] per digit whose coordinate changes.
    Send { x: &'a ValueName, hops: &'a [Hop] },
    /// Gets the value `x` of another program of the file, and splits it as the output type says. **Provisional** (SPEC 1.4).
    Move { x: &'a ValueName, from: &'a Name },
    /// Does the lines of its [`Body`](crate::Body) several times. **Provisional** (SPEC 1.7). [`crate::unroll`] writes them out.
    Loop { rounds: &'a Rounds, carry: &'a [Carry] },
}

/// What only instructions that are computed on one device answer.
pub trait Computation: Send + Sync {
    /// What becomes of an axis of an operand (counted from 0). There is no default: forgetting that an axis is summed would hide
    /// wrong padding values (PD4).
    fn fate(&self, op: &Op, operand: usize, axis: &Name) -> Fate;

    /// How many multiplications there are, for estimates of time.
    fn muls(&self) -> Muls {
        Muls::Unknown
    }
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

/// What becomes of the cells of an input axis, and so of its padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fate {
    /// They are added up.
    Summed,
    /// The result does not depend on padded cells.
    Dropped,
    /// They are still there, under this name.
    Stays(Name),
}

/// How many multiplications the instruction does, for estimates of time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Muls {
    /// It also does something else, such as divisions, so a number would not describe it.
    #[default]
    Unknown,
    None,
    /// One for every cell read.
    PerCellRead,
    /// One for every cell of the result.
    PerCellWritten,
    /// One for every combination of the axes of all inputs.
    PerCombination,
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
    /// Operands are written without axes.
    pub(crate) bare: bool,
    /// What follows the operands. Only `load` has such a text.
    pub(crate) tail: &'static str,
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
    /// A whole level: `group=chip`.
    Level,
    /// A level, or a stage within one: `group=chip[{0 1}{2 3}]`.
    LevelOrStage,
    Order,
    ReduceOp,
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
        Syntax { name: keep(name), operands, bare: false, tail: "", attrs: vec![], results: 1 }
    }

    /// `operands` values, of which only the names are written. The line reads them as this device holds them, which is usual for communication.
    pub fn names(name: &str, operands: usize) -> Syntax {
        Syntax { bare: true, ..Syntax::values(name, operands) }
    }

    /// Adds an attribute after the others: ` axis=ffn`.
    pub fn attr(self, key: &str, kind: AttrKind) -> Syntax {
        self.attr_under(None, key, kind)
    }

    /// `rule` is the one to report if the attribute cannot be read.
    pub(crate) fn attr_under(mut self, rule: Option<Rule>, key: &str, kind: AttrKind) -> Syntax {
        let text = match kind {
            AttrKind::Hops => "", // it has three keys of its own
            AttrKind::Rounds => "",
            AttrKind::Carry => " carry ",
            _ if key.is_empty() => " ",
            _ => keep(&format!(" {key}=")),
        };
        self.attrs.push(AttrDef { key: keep(key), text, kind, rule });
        self
    }

    /// Changes the number of results, which is 1 without this.
    pub fn results(self, results: usize) -> Syntax {
        Syntax { results, ..self }
    }

    /// The instruction name.
    pub fn name(&self) -> &'static str {
        self.name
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
        let only = |k| matches!(k, AttrKind::Coords | AttrKind::Hops | AttrKind::Program | AttrKind::Rounds | AttrKind::Carry);
        let a = self.attrs.iter().find(|a| only(a.kind))?;
        Some(DefinitionError::Reserved { name, kind: a.kind })
    }
}

/// For messages.
impl fmt::Display for Syntax {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let value = if self.bare { "<value>" } else { "<value>[<axes>]" };
        write!(f, "{} {}{}", self.name, vec![value; self.operands].join(", "), self.tail)?;
        self.attrs.iter().try_for_each(|a| write!(f, "{}<{}>", a.text, format!("{:?}", a.kind).to_lowercase()))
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
