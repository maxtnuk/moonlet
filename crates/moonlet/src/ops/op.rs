//! [`Op`]: what a line does.

use super::{AttrDef, AttrKind, Def, find, Kind, REST};
use crate::ir::decimal::Decimal;
use crate::error::OpError;
use crate::ir::order::ReduceOrder;
use crate::types::{Carry, Coord, FileAxis, Hop, Name, Operand, Range, ReduceGroup, ReduceOp, Rounds, ValueName};

/// What a line does: an instruction with its operands and attributes, which always fit its [`Syntax`](super::Syntax).
#[derive(Debug, Clone)]
pub struct Op {
    pub(super) def: Def,
    pub(super) operands: Vec<Operand>,
    pub(super) attrs: Vec<Attr>,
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
    /// `[layer:4=0, h]`: the axes of the file, if only one entry of some of them is read. Not written if it is empty. Only in `load`.
    File(Vec<FileAxis>),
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

    /// `load x ← ext`, or `load x[layer:4=0, h] ← ext`, if `file` has the axes of the file.
    pub fn load(source: ValueName, file: Vec<FileAxis>) -> Result<Op, OpError> {
        Op::new("load", vec![Operand { value: source, axes: vec![] }], vec![Attr::File(file), Attr::Coords(vec![])])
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
            a => Err(OpError::not(key, a, AttrKind::Axis)),
        }
    }

    /// The axes that an attribute names: `contract=kv,g,hd`, also if the definition allows only one.
    pub fn axes(&self, key: &str) -> Result<&[Name], OpError> {
        match self.attr(key)? {
            Attr::Axis(n) => Ok(std::slice::from_ref(n)),
            Attr::Axes(ns) => Ok(ns),
            a => Err(OpError::not(key, a, AttrKind::Axes)),
        }
    }

    /// A number: `n=16`.
    pub fn number(&self, key: &str) -> Result<u64, OpError> {
        match self.attr(key)? {
            Attr::Number(n) => Ok(*n),
            a => Err(OpError::not(key, a, AttrKind::Number)),
        }
    }

    /// A number that need not be whole: `eps=1e-5`.
    pub fn decimal(&self, key: &str) -> Result<f64, OpError> {
        match self.attr(key)? {
            Attr::Decimal(n) => Ok(n.get()),
            a => Err(OpError::not(key, a, AttrKind::Decimal)),
        }
    }

    /// A new axis and its size: `k=best:2`.
    pub fn new_axis(&self, key: &str) -> Result<(&Name, usize), OpError> {
        match self.attr(key)? {
            Attr::NewAxis { name, size } => Ok((name, *size)),
            a => Err(OpError::not(key, a, AttrKind::NewAxis)),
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
