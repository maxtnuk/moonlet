//! Instructions. The parser, the printer, the verifier and the crates that split, run and count know an instruction only through
//! the traits of this module, so a new one needs no change in any of them.
//!
//! - An [`Op`] is one line, as **data**: the instruction, the values read, and the attributes. Reading, printing and comparing are the same for all.
//! - An [`Instruction`] is **behaviour**: how its lines are written, and what the result must be. What only some answer is in a
//!   trait of its own: [`Collective`], for what a group does together. [`Kind`] says which it is.
//! - An [`OpDef`] is an instruction in one line of text. That is enough for most that compute.
//!
//! # Definitions
//! A definition says the operands, the attributes, the axes of the results, and a **rule** for every axis, i.e. what
//! happens if the axis is split over devices:
//!
//! - *keep*: every piece can be computed alone, and the result is split the same way.
//! - *sum*: the axis is summed away, so the pieces of the devices are partial sums (`+chip`).
//! - *whole*: the axis must be neither split nor padded. **An axis without a rule is whole:** slower, never wrong.
//!
//! It is the same in Rust and in a system file (`SPEC.md` 1.5, provisional):
//!
//! ```
//! use moonlet::{ops, Op, OpDef};
//!
//! let sort: OpDef = "sort x{*, over} → {*, over} whole over".parse().unwrap();
//! ops::register(sort).unwrap();
//! let line: Op = "sort x[tok, hidden] over=hidden".parse().unwrap();
//! assert_eq!(line.axis("over").unwrap().as_str(), "hidden");
//! ```
//!
//! `*` stands for all other axes, which are kept. Every name in braces is an attribute of the instruction that says which axis
//! is meant.
//!
//! # Where instructions come from
//! - [`standard`](find) ones are always there.
//! - A file brings definitions with `op` lines. Then every tool can check it, also one that has never heard of the instruction.
//! - A Rust program can put more into a table ([`Instructions`]) and read with that, or [`register`] them in the default one. Only there can an instruction have code: a definition with
//!   [`OpDef::with_code`], or another implementation of [`Instruction`]. The repository has a collective made like that in `examples/reduce-scatter`.

mod collective;
mod cut;
mod def;
mod for_tools;
mod instruction;
mod regroup;
mod rules;
mod standard;
mod structure;

pub use def::{AxisRule, Code, OpDef};
pub use for_tools::{ForTools, InParts, Muls};
pub use instruction::{AttrKind, Collective, Def, Instruction, Kind, Party, Syntax};
pub use regroup::{runs, NoRun, Regroup};
pub(crate) use def::{Axes, Clause, Elems, Pattern, Slot, Var};
pub(crate) use instruction::AttrDef;

use crate::decimal::Decimal;
use crate::dtype::DTypes;
use crate::memory::MemoryKinds;
use crate::error::{DefinitionError, OpError};
use crate::order::ReduceOrder;
use crate::types::{Carry, Coord, Hop, Name, Operand, Range, ReduceGroup, ReduceOp, Rounds, ValueName};
use std::any::TypeId;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

/// What a line does: an instruction with its operands and attributes, which always fit its [`Syntax`].
#[derive(Debug, Clone)]
pub struct Op {
    def: Def,
    operands: Vec<Operand>,
    attrs: Vec<Attr>,
}

impl PartialEq for Op {
    fn eq(&self, o: &Op) -> bool {
        self.def == o.def && self.operands == o.operands && self.attrs == o.attrs
    }
}

impl Eq for Op {}

/// The value of an attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Attr {
    /// `over=hidden`.
    Axis(Name),
    /// `contract=kv,g,hd`.
    Axes(Vec<Name>),
    /// `k=best:2`: an axis that the result has in the place of another one.
    NewAxis { name: Name, size: usize },
    /// `n=16`.
    Number(u64),
    /// `eps=1e-5`.
    Decimal(Decimal),
    /// `16→18`, only in `pad`.
    Resize { from: usize, to: usize },
    /// `..4096→×8`: from a size of which only an upper bound is known, to the smallest multiple of 8 that fits. Only in `pad`.
    ResizeUpTo { max: usize, parts: usize },
    /// `tok→t`, optionally with a condition that limits the range of the new axis. Only in `rename`.
    Renaming { from: Name, to: Name, range: Option<Range> },
    /// `hidden→head:4,hd:2`: an axis and those that it is taken apart into, the one that counts most first. Only in `unflatten`.
    Unflatten { from: Name, to: Vec<(Name, usize)> },
    /// `head,hd→hidden`, the axis that counts most first. Only in `flatten`.
    Flatten { from: Vec<Name>, to: Name },
    /// `mix→post:4`: the axis that is cut, and the one that the cells have in the result. Only in `cut`.
    Cut { from: Name, to: Name, size: usize },
    /// `win,pick→at`: an axis for every operand, and the one that they are together. Only in `join`.
    Join { from: Vec<Name>, to: Name },
    /// `group=chip`, or a stage `group=chip[{0 1}{2 3}]`.
    Group(ReduceGroup),
    /// `order=[0 1]`: device numbers within the group, one per piece.
    Order(Vec<usize>),
    /// `op=sum`.
    ReduceOp(ReduceOp),
    /// `order=[0 1 2 3]` of a sum.
    ReduceOrder(ReduceOrder),
    /// `at=node:0,chip:0`. Not written if it is empty. Only in `load`.
    Coords(Vec<Coord>),
    /// `group=pod·node from=0·1 to=1·0`. Only in `send`.
    Hops(Vec<Hop>),
    /// `from=prep`. Only in `move`.
    Program(Name),
    /// `l:3`. Only in `loop`.
    Rounds(Rounds),
    /// `carry h=embed`. Not written if it is empty. Only in `loop`.
    Carry(Vec<Carry>),
}

impl Op {
    /// A line of the instruction `name`. An error if the default table does not have it, or if operands or attributes do not fit it.
    /// Attributes are in the order of the text.
    pub fn new(name: &str, operands: Vec<Operand>, attrs: Vec<Attr>) -> Result<Op, OpError> {
        Op::of(find(name).ok_or_else(|| OpError::Unknown { name: name.to_string() })?, operands, attrs)
    }

    /// Like [`Op::new`], for an instruction that a file defines.
    pub fn of(def: Def, operands: Vec<Operand>, attrs: Vec<Attr>) -> Result<Op, OpError> {
        let s = def.syntax();
        let fits = s.takes(operands.len()) && attrs.len() == s.attrs.len() && attrs.iter().zip(&s.attrs).all(|(a, d)| d.kind.fits(a) && !matches!(a, Attr::Decimal(n) if !n.fits(d.key)));
        if !fits || s.bare && operands.iter().any(|o| !o.axes.is_empty()) {
            return Err(OpError::Misfit { definition: def.to_string() });
        }
        let infinite = |(a, d): (&Attr, &AttrDef)| match a {
            Attr::Decimal(n) if !def.definition().is_none_or(|def| def.takes(*n)) => Some(OpError::Infinite { op: def.name(), key: d.key, value: *n }),
            _ => None,
        };
        attrs.iter().zip(&s.attrs).find_map(infinite).map_or(Ok(()), Err)?;
        Ok(Op { def, operands, attrs })
    }

    /// The instruction name used in the text.
    pub fn mnemonic(&self) -> &'static str {
        self.def.name()
    }

    /// The instruction.
    pub fn def(&self) -> &Def {
        &self.def
    }

    /// To put another attribute of the same kind in the place of one.
    pub(crate) fn attrs_mut(&mut self) -> &mut [Attr] {
        &mut self.attrs
    }

    /// Who does the work.
    pub fn kind(&self) -> Kind<'_> {
        self.def.kind(self)
    }

    /// This line, if it is of the instruction with this name.
    pub fn computes(&self, name: &str) -> Option<&Op> {
        (self.mnemonic() == name).then_some(self)
    }

    /// The number of results. A `loop` can have more: this is how many values it carries.
    pub fn results(&self) -> usize {
        if let Kind::Loop { carry, .. } = self.kind() { carry.len() } else { self.def.syntax().results }
    }

    /// The values of the same program that are read. Empty for `load`, which reads from outside, and `move`, which reads from another program.
    /// Those that lines inside of a `loop` read are only in [`Instr::reads`](crate::Instr::reads).
    pub fn inputs(&self) -> Vec<&ValueName> {
        match self.kind() {
            Kind::Load { .. } | Kind::Move { .. } => vec![],
            Kind::Loop { carry, .. } => carry.iter().map(|c| &c.first).collect(),
            Kind::Compute | Kind::Collective(_) | Kind::Send { .. } => self.operands.iter().map(|o| &o.value).collect(),
        }
    }

    /// The operands that are written with their axes: all or none.
    pub fn written_axes(&self) -> &[Operand] {
        if self.def.syntax().bare { &[] } else { &self.operands }
    }

    /// Communication and padding write only the name of a value; their operands have no axes here.
    pub fn operands(&self) -> &[Operand] {
        &self.operands
    }

    pub fn operands_mut(&mut self) -> &mut [Operand] {
        &mut self.operands
    }

    /// In the order of the text.
    pub fn attrs(&self) -> &[Attr] {
        &self.attrs
    }

    /// The attributes with their names. `16→18`, `tok→t` and the digits of a `send` have the empty name.
    pub fn named_attrs(&self) -> impl Iterator<Item = (&'static str, &Attr)> {
        self.def.syntax().attrs.iter().map(|d| d.key).zip(&self.attrs)
    }

    /// The attribute `key`. An error if the definition has none.
    pub fn attr(&self, key: &str) -> Result<&Attr, OpError> {
        self.named_attrs().find(|(k, _)| *k == key).map(|(_, a)| a).ok_or_else(|| OpError::NoAttribute { op: self.mnemonic(), key: key.to_string() })
    }

    /// Changes an attribute. An error if the definition has none like that.
    pub fn set(&mut self, key: &str, to: Attr) -> Result<(), OpError> {
        let Some(k) = self.def.syntax().attrs.iter().position(|d| d.key == key && d.kind.fits(&to)) else {
            return Err(OpError::CannotBe { op: self.mnemonic(), key: key.to_string(), value: to.into() });
        };
        self.attrs[k] = to;
        Ok(())
    }

    /// The axis that an attribute names: `over=hidden`.
    pub fn axis(&self, key: &str) -> Result<&Name, OpError> {
        match self.attr(key)? {
            Attr::Axis(n) => Ok(n),
            a => Err(not(key, a, AttrKind::Axis)),
        }
    }

    /// The axes that an attribute names: `contract=kv,g,hd`, also if the definition allows only one.
    pub fn axes(&self, key: &str) -> Result<&[Name], OpError> {
        match self.attr(key)? {
            Attr::Axis(n) => Ok(std::slice::from_ref(n)),
            Attr::Axes(ns) => Ok(ns),
            a => Err(not(key, a, AttrKind::Axes)),
        }
    }

    /// A number: `n=16`.
    pub fn number(&self, key: &str) -> Result<u64, OpError> {
        match self.attr(key)? {
            Attr::Number(n) => Ok(*n),
            a => Err(not(key, a, AttrKind::Number)),
        }
    }

    /// A number that need not be whole: `eps=1e-5`.
    pub fn decimal(&self, key: &str) -> Result<f64, OpError> {
        match self.attr(key)? {
            Attr::Decimal(n) => Ok(n.get()),
            a => Err(not(key, a, AttrKind::Decimal)),
        }
    }

    /// A new axis and its size: `k=best:2`.
    pub fn new_axis(&self, key: &str) -> Result<(&Name, usize), OpError> {
        match self.attr(key)? {
            Attr::NewAxis { name, size } => Ok((name, *size)),
            a => Err(not(key, a, AttrKind::NewAxis)),
        }
    }

    /// The level that `group=` names, also if the line does only a stage within it.
    pub fn level(&self) -> Option<&Name> {
        match self.group()? {
            ReduceGroup::Level(level) | ReduceGroup::Stage { level, .. } => Some(level),
        }
    }

    /// The level and the groups of `group=chip[{0 1}{2 3}]`.
    pub fn stage(&self) -> Option<(&Name, &[Vec<usize>])> {
        match self.group()? {
            ReduceGroup::Stage { level, sets } => Some((level, sets)),
            ReduceGroup::Level(_) => None,
        }
    }

    fn group(&self) -> Option<&ReduceGroup> {
        self.attrs.iter().find_map(|a| if let Attr::Group(g) = a { Some(g) } else { None })
    }

    /// How values are combined: `op=sum`.
    pub fn reduce_op(&self) -> Result<ReduceOp, OpError> {
        let found = self.attrs.iter().find_map(|a| if let Attr::ReduceOp(r) = a { Some(*r) } else { None });
        found.ok_or(OpError::NoReduceOp { op: self.mnemonic() })
    }

    /// In which order a sum is made: the `order=` of `all_reduce` and `switch_reduce`.
    pub fn reduce_order(&self) -> Option<&ReduceOrder> {
        self.attrs.iter().find_map(|a| if let Attr::ReduceOrder(o) = a { Some(o) } else { None })
    }

    /// The `order=[0 1]` of pieces, as in `all_gather`.
    pub fn order(&self) -> Option<&[usize]> {
        self.attrs.iter().find_map(|a| if let Attr::Order(o) = a { Some(&o[..]) } else { None })
    }

    /// The attribute that names this axis; `*` if none does.
    pub(crate) fn key_of(&self, axis: &Name) -> &'static str {
        let named = |a: &Attr| match a {
            Attr::Axis(n) => n == axis,
            Attr::Axes(ns) | Attr::Join { from: ns, .. } => ns.contains(axis),
            Attr::Cut { from, .. } => from == axis,
            _ => false,
        };
        self.named_attrs().find(|(_, a)| named(a)).map_or(REST, |(k, _)| k)
    }
}

fn not(key: &str, value: &Attr, want: AttrKind) -> OpError {
    OpError::Not { key: key.to_string(), value: value.clone().into(), want }
}

/// What stands for all axes without a name in a definition.
pub(crate) const REST: &str = "*";

/// The Rust type of an instruction, and the instruction.
type Known = (TypeId, Def);

/// A table of what a text can name: the standard instructions, element types ([`DTypes`]) and kinds of memory ([`MemoryKinds`]), and those that somebody adds.
///
/// It is a plain value. Fill it, and then share it between threads by reference or in an [`Arc`]; nothing in it changes by itself.
/// What reads text takes one: [`System::parse_with`](crate::System::parse_with), `moonlet_split::split_with` and others that end in `_with`.
///
/// ```
/// use moonlet::{ops::Instructions, OpDef, System};
///
/// let mut known = Instructions::standard();
/// known.add("double x{*} → {*}".parse::<OpDef>().unwrap()).unwrap();
/// let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  \
///             chip:ld1: load x ← ext → x : {tok:8} f64 ^\n  chip:d1: double x[tok] → y : {tok:8} f64 ^  after(chip:ld1)\n  return y\n";
/// std::thread::scope(|s| {
///     s.spawn(|| System::parse_with("a.system.moonlet", text, &known).unwrap());
///     s.spawn(|| System::parse_with("b.system.moonlet", text, &known).unwrap());
/// });
/// ```
#[derive(Debug, Clone)]
pub struct Instructions {
    all: BTreeMap<&'static str, Known>,
    dtypes: DTypes,
    memories: MemoryKinds,
}

/// The standard ones.
impl Default for Instructions {
    fn default() -> Instructions {
        Instructions::standard()
    }
}

impl Instructions {
    /// Those that are always there.
    pub fn standard() -> Instructions {
        let computed = standard::all().into_iter().map(|d| (TypeId::of::<OpDef>(), d.into()));
        let others = collective::all().into_iter().chain(structure::all()).map(|d| (TypeId::of::<()>(), d));
        Instructions { all: computed.chain(others).map(|k: Known| (k.1.name(), k)).collect(), dtypes: DTypes::standard(), memories: MemoryKinds::standard() }
    }

    /// The element types.
    pub fn dtypes(&self) -> &DTypes {
        &self.dtypes
    }

    /// To add an element type: `known.dtypes_mut().add(…)`.
    pub fn dtypes_mut(&mut self) -> &mut DTypes {
        &mut self.dtypes
    }

    /// The kinds of memory.
    pub fn memories(&self) -> &MemoryKinds {
        &self.memories
    }

    /// To add a kind of memory: `known.memories_mut().add(…)`.
    pub fn memories_mut(&mut self) -> &mut MemoryKinds {
        &mut self.memories
    }

    /// The instruction with this name.
    pub fn find(&self, name: &str) -> Option<Def> {
        self.all.get(name).map(|k| k.1.clone())
    }

    /// All names, sorted.
    pub fn names(&self) -> Vec<&'static str> {
        self.all.keys().copied().collect()
    }

    /// Adds an instruction. An error if the name has another definition, or if the instruction cannot be written. To add the same
    /// one again changes nothing.
    ///
    /// A file that uses it can be read only with a table that has it, unless it is a definition and the file brings it as an `op` line.
    pub fn add<T: Instruction + 'static>(&mut self, def: T) -> Result<(), DefinitionError> {
        if let Some(why) = def.syntax().refused() {
            return Err(why);
        }
        let new: Known = (TypeId::of::<T>(), def.into());
        let old = self.all.entry(new.1.name()).or_insert_with(|| new.clone());
        // what an instruction without a definition does is known only by its type
        let same = old.0 == new.0 && old.1.syntax() == new.1.syntax() && *old.1 == *new.1;
        if same { Ok(()) } else { Err(other_definition(&*old.1)) }
    }

    /// Adds the definition of an `op` line to those of a file. An error if the name is taken or has another definition here.
    pub fn declare(&self, file: &mut Vec<Arc<OpDef>>, def: OpDef) -> Result<(), DefinitionError> {
        let name = def.name();
        if file.iter().any(|d| d.name() == name) {
            return Err(DefinitionError::Twice { name });
        }
        let known = self.find(name);
        match known.as_ref().map(|k| (k, k.definition())) {
            None if name != "recv" => file.push(Arc::new(def)),
            // the one that is here can say more, such as the number of multiplications
            Some((_, Some(k))) if *k == def => file.push(Arc::new(k.clone())),
            Some((k, Some(_))) => return Err(other_definition(&**k)),
            _ => return Err(DefinitionError::NotDefinable { name }),
        }
        Ok(())
    }
}

/// The table of whoever names none. A convenience for programs that need only one; what is here is not needed anywhere else.
static DEFAULT: LazyLock<RwLock<Arc<Instructions>>> = LazyLock::new(|| RwLock::new(Arc::new(Instructions::standard())));

/// The default table as it is now. Later calls of [`register`] do not change it.
pub fn known() -> Arc<Instructions> {
    DEFAULT.read().expect("nothing panics while it is locked").clone()
}

/// [`Instructions::find`] in the default table.
pub fn find(name: &str) -> Option<Def> {
    known().find(name)
}

/// [`Instructions::add`] to the default table, for everything that is read afterwards without another table.
pub fn register<T: Instruction + 'static>(def: T) -> Result<(), DefinitionError> {
    change_default(|all| all.add(def))
}

pub(crate) fn change_default<T>(change: impl FnOnce(&mut Instructions) -> T) -> T {
    change(Arc::make_mut(&mut DEFAULT.write().expect("nothing panics while it is locked")))
}

fn other_definition(known: &dyn Instruction) -> DefinitionError {
    let code = known.definition().is_none_or(|d| !matches!(d.axes, Axes::Rules));
    DefinitionError::Other { name: known.name(), known: known.to_string(), code }
}

/// Texts live as long as the process, once each: there are only as many as there are different names in definitions.
pub(crate) fn keep(text: &str) -> &'static str {
    static TEXTS: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut all = TEXTS.lock().expect("nothing panics while it is locked");
    if let Some(t) = all.get(text) {
        return t;
    }
    let t: &'static str = Box::leak(text.into());
    all.insert(t);
    t
}
