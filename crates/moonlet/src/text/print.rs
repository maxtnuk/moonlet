//! There is exactly one form and no settings: it is the `Display` of every type.

use crate::ops::{Attr, Op, FROM_OUTSIDE};
use crate::types::{
    Axis, Bound, Cond, Coord, Digit, FileAxis, Instr, InstrId, InstrRef, Layer, Mark, MarkKind, Operand, OperandAxis, Placement, Range, ReduceGroup,
    ReduceOp, Rounds, Size, Type, Value, ValueName,
};
use std::fmt::{Display, Formatter, Result};

/// `after(chip:ld1, chip:ld2)`
pub(crate) struct After<'a>(pub(crate) &'a [InstrRef]);

impl Display for After<'_> {
    fn fmt(&self, f: &mut Formatter) -> Result {
        f.write_str("after(")?;
        list(f, self.0, ", ")?;
        f.write_str(")")
    }
}

pub(crate) fn list<T: Display>(f: &mut Formatter, items: &[T], sep: &str) -> Result {
    for (i, x) in items.iter().enumerate() {
        if i > 0 {
            f.write_str(sep)?;
        }
        write!(f, "{x}")?;
    }
    Ok(())
}

/// Nothing, `/chip`, or `/(node·chip)`.
fn split(f: &mut Formatter, digits: &[Digit]) -> Result {
    match digits {
        [] => Ok(()),
        [d] => write!(f, "/{d}"),
        ds => {
            f.write_str("/(")?;
            list(f, ds, "·")?;
            f.write_str(")")
        }
    }
}

fn layer(f: &mut Formatter, l: &Option<Layer>) -> Result {
    l.iter().try_for_each(|l| write!(f, "@{l}"))
}

impl Display for Layer {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self {
            Layer::Number(n) => write!(f, "{n}"),
            Layer::Loop(l) => write!(f, "{l}"),
        }
    }
}

/// The first line only, if it has a [`Body`](crate::Body): [`crate::Placed`] knows the binary, on which the order of the lines depends.
impl Display for Instr {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}: {} → {}", self.id, self.op, self.out)?;
        self.more.iter().try_for_each(|v| write!(f, ", {v}"))?;
        if !self.after.is_empty() {
            write!(f, "  {}", After(&self.after))?;
        }
        Ok(())
    }
}

impl Display for Value {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{} : {}", self.name, self.ty)
    }
}

impl Display for InstrId {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}", self.name)?;
        layer(f, &self.layer)
    }
}

impl Display for InstrRef {
    fn fmt(&self, f: &mut Formatter) -> Result {
        self.section.iter().try_for_each(|s| write!(f, "{s}/"))?;
        write!(f, "{}:{}", self.binary, self.id)
    }
}

impl Display for ValueName {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}", self.base)?;
        layer(f, &self.layer)?;
        self.suffix.iter().try_for_each(|s| write!(f, ".{s}"))
    }
}

impl Display for Type {
    fn fmt(&self, f: &mut Formatter) -> Result {
        f.write_str("{")?;
        list(f, &self.axes, ", ")?;
        write!(f, "}} {}", self.elem)?;
        match &self.placement {
            Placement::Full(rounds) => {
                f.write_str(" ^")?;
                rounds.iter().try_for_each(|d| write!(f, " +{d}"))?;
            }
            Placement::Marks(ms) => ms.iter().try_for_each(|m| write!(f, " {m}"))?,
        }
        self.owner.iter().try_for_each(|c| write!(f, " @{c}"))?;
        self.memory.iter().try_for_each(|m| write!(f, " in {m}"))
    }
}

impl Display for Axis {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}", self.name)?;
        match self.size {
            Size::Unknown => {}
            Size::Exact(n) => write!(f, ":{n}")?,
            Size::Padded { actual, to } => write!(f, ":{actual}▹{to}")?,
            Size::UpTo(max) => write!(f, ":..{max}")?,
            Size::PaddedUpTo { max, parts } => write!(f, ":..{max}▹×{parts}")?,
        }
        split(f, &self.split)
    }
}

impl Display for Digit {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}", self.level)?;
        self.part.map_or(Ok(()), |p| write!(f, ".{}", p.letter()))
    }
}

impl Display for Coord {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}:{}", self.digit, self.index)
    }
}

impl Display for Mark {
    fn fmt(&self, f: &mut Formatter) -> Result {
        let c = match self.kind {
            MarkKind::Replicated => '^',
            MarkKind::Partial => '+',
        };
        write!(f, "{c}{}", self.digit)
    }
}

impl Display for Operand {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}[", self.value)?;
        list(f, &self.axes, ", ")?;
        f.write_str("]")
    }
}

impl Display for FileAxis {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self {
            FileAxis::All(name) => write!(f, "{name}"),
            FileAxis::One { name, size, at } => write!(f, "{name}:{size}={at}"),
        }
    }
}

impl Display for OperandAxis {
    fn fmt(&self, f: &mut Formatter) -> Result {
        write!(f, "{}", self.name)?;
        split(f, &self.split)
    }
}

/// Without its result: `sort x[tok, hidden] over=hidden`.
impl Display for Op {
    fn fmt(&self, f: &mut Formatter) -> Result {
        let s = self.def().syntax();
        write!(f, "{}{}", s.name, s.gap())?;
        for (i, x) in self.operands().iter().enumerate() {
            f.write_str(if i > 0 { ", " } else { "" })?;
            if s.bare { write!(f, "{}", x.value)? } else { write!(f, "{x}")? }
        }
        let written = s.attrs.iter().zip(self.attrs()).filter(|(_, a)| !matches!(a, Attr::Coords(at) if at.is_empty()) && !matches!(a, Attr::Carry(all) if all.is_empty()));
        written.into_iter().try_for_each(|(d, a)| write!(f, "{}{a}", d.text))
    }
}

impl Display for Attr {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self {
            Attr::Axis(n) => write!(f, "{n}"),
            Attr::Axes(ns) => list(f, ns, ","),
            Attr::NewAxis { name, size } => write!(f, "{name}:{size}"),
            Attr::Number(n) => write!(f, "{n}"),
            Attr::Decimal(n) => write!(f, "{n}"),
            Attr::Group(g) => write!(f, "{g}"),
            Attr::Order(order) => {
                f.write_str("[")?;
                list(f, order, " ")?;
                f.write_str("]")
            }
            Attr::ReduceOp(op) => write!(f, "{op}"),
            Attr::ReduceOrder(o) => write!(f, "{o}"),
            Attr::File(axes) => {
                if !axes.is_empty() {
                    f.write_str("[")?;
                    list(f, axes, ", ")?;
                    f.write_str("]")?;
                }
                f.write_str(FROM_OUTSIDE)
            }
            Attr::Coords(at) => list(f, at, ","),
            Attr::Program(name) => write!(f, "{name}"),
            Attr::Rounds(r) => r.fmt(f),
            Attr::Carry(all) => {
                for (i, c) in all.iter().enumerate() {
                    f.write_str(if i > 0 { ", " } else { "" })?;
                    write!(f, "{}={}", c.name, c.first)?;
                }
                Ok(())
            }
            Attr::Hops(hops) => {
                f.write_str(" group=")?;
                list(f, &hops.iter().map(|h| &h.digit).collect::<Vec<_>>(), "·")?;
                f.write_str(" from=")?;
                list(f, &hops.iter().map(|h| h.from).collect::<Vec<_>>(), "·")?;
                f.write_str(" to=")?;
                list(f, &hops.iter().map(|h| h.to).collect::<Vec<_>>(), "·")
            }
            Attr::Resize { from, to } => write!(f, "{from}→{to}"),
            Attr::Unflatten { from, to } => {
                write!(f, "{from}→")?;
                list(f, &to.iter().map(|(name, size)| format!("{name}:{size}")).collect::<Vec<_>>(), ",")
            }
            Attr::Flatten { from, to } => {
                list(f, from, ",")?;
                write!(f, "→{to}")
            }
            Attr::Cut { from, to, size } => write!(f, "{from}→{to}:{size}"),
            Attr::Join { from, to } => {
                list(f, from, ",")?;
                write!(f, "→{to}")
            }
            Attr::ResizeUpTo { max, parts } => write!(f, "..{max}→×{parts}"),
            Attr::Renaming { from, to, range: None } => write!(f, "{from}→{to}"),
            Attr::Renaming { from, to, range: Some(Range::UpTo(b)) } => write!(f, "{{{from} → {to}:{from} ≤ {b}}}"),
            Attr::Renaming { from, to, range: Some(Range::Where(cs)) } => {
                write!(f, "{{{from} → {to}:{from} | ")?;
                for (i, c) in cs.iter().enumerate() {
                    f.write_str(if i > 0 { " ∧ " } else { "" })?;
                    match c {
                        Cond::Same { dim, new_first: false } => write!(f, "same {dim}({from}, {to})")?,
                        Cond::Same { dim, new_first: true } => write!(f, "same {dim}({to}, {from})")?,
                        Cond::UpTo(b) => write!(f, "{to} ≤ {b}")?,
                    }
                }
                f.write_str("}")
            }
        }
    }
}

impl Display for Rounds {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self.first {
            0 => write!(f, "{}:{}", self.name, self.count),
            n => write!(f, "{}:{n}..{}", self.name, (n + self.count).saturating_sub(1)),
        }?;
        if self.ahead > 0 { write!(f, " ahead={}", self.ahead) } else { Ok(()) }
    }
}

impl Display for ReduceGroup {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self {
            ReduceGroup::Level { .. } => list(f, &self.digits(), "·"),
            ReduceGroup::Stage { level, sets } => {
                write!(f, "{level}[")?;
                for s in sets {
                    f.write_str("{")?;
                    list(f, s, " ")?;
                    f.write_str("}")?;
                }
                f.write_str("]")
            }
        }
    }
}

impl Display for ReduceOp {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self {
            ReduceOp::Sum => f.write_str("sum"),
        }
    }
}

impl Display for Bound {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self {
            Bound::Axis(a) => write!(f, "{a}"),
            Bound::Table { table, axis } => write!(f, "{table}[{axis}]"),
        }
    }
}
