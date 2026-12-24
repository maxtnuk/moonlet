//! A placement file as types. The parser makes them, and so can a program; [`std::fmt::Display`] writes the canonical form.
//!
//! `parse` reads the text, and `sizes` looks for axes without a size. What the names mean is not known here: [`Placement::bind`] says that.

mod parse;
mod sizes;

use moonlet::Name;
use moonlet_logical::syntax::Comments;
use moonlet_logical::{Ident, Pos};
use moonlet_utils::text::join;
use std::fmt::{self, Display, Formatter};

/// The word before the `:` of a [`LineKind::Time`]. A level can have this name too, because a line about a level has no number after its axis.
pub(crate) const TIME: &str = "time";
/// The word for [`InTurn::ahead`], as in a loop of a plan.
pub(crate) const AHEAD: &str = "ahead";

/// A whole file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    pub comments: Comments,
    /// The function that is placed, with all that it calls.
    pub function: Ident,
    /// A name for the topology. It has no meaning.
    pub on: Ident,
    pub lines: Vec<Line>,
    /// Comments after the last line.
    pub end: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub comments: Comments,
    pub kind: LineKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LineKind {
    /// `node,chip: (kv · g)`: divides something over all devices of these levels. Outer levels first.
    Divide { levels: Vec<LevelRef>, what: What },
    /// `kv → (chip·node)`: which level counts most when the pieces of an axis are numbered. Without this it is the outer one.
    Order { axis: Ident, levels: Vec<LevelRef> },
    /// `k, attention.v → whole` or `a → chip: h`: how these values are divided after they are made. Whoever reads them reads the changed one.
    Change { values: Vec<ValueRef>, to: Target },
    /// `time: tok:8`: every device computes what has this axis in so many pieces, one after the other.
    Time(InTurn),
}

/// `tok:32 ahead=2`: the pieces that every device computes one after the other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InTurn {
    pub axis: Ident,
    pub pieces: usize,
    /// How many pieces can begin before one is over, if they are rounds of a loop. 0 if they are not to
    /// overlap. `None` if the line does not say it: they do not overlap either, but a warning says so.
    pub ahead: Option<usize>,
}

/// A value of the model: an input of the function that is placed, or what one of its lines makes. In a function that is called, the
/// name of the function comes before it: `attention.k`, which is this value in every call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueRef(pub Vec<Ident>);

/// What becomes of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// Every device has all of it.
    Whole,
    /// Over these levels, only this axis is divided, or none: `chip: whole`. Other levels stay as they are. Outer levels first.
    Over { levels: Vec<LevelRef>, axis: Option<Ident> },
}

/// A level of the topology, by the name of what it consists of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelRef {
    pub name: Name,
    pub pos: Pos,
}

/// What a line divides. Lists are never empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum What {
    /// `ffn`: this axis in all values.
    Axis(Ident),
    /// `(kv · g)`: the devices are divided among several axes. The first one gets the outer part.
    Axes(Vec<Part>),
    /// `W.ffn, V.ffn`: the axis of these inputs only. Of a value that is returned, it is an axis that stays divided at the end.
    Inputs(Vec<InputAxis>),
    /// `layer (8·6·6)`: layers in blocks of these sizes.
    Blocks(Ident, Vec<usize>),
}

/// `kv` or `kv:4`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub axis: Ident,
    /// The number of pieces. By default as many as there are entries, or devices left.
    pub pieces: Option<usize>,
}

/// `p.down.ffn`: the axis `ffn` of the input `p.down`. `kc.new.kv` is that of the result `kc` next to an input `kc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputAxis {
    pub input: Vec<Ident>,
    pub axis: Ident,
}

impl Placement {
    /// The axis that is computed in pieces one after the other, and how many. [`Placement::bind`] refuses a second one.
    ///
    /// Without this, a plan has the lines of the model, so one that cannot be proven to compute the model is a mistake of the compiler. Pieces are
    /// other lines than those of the model, and that they cannot be proven to be the same says nothing.
    pub fn time(&self) -> Option<&InTurn> {
        self.lines.iter().find_map(|l| if let LineKind::Time(t) = &l.kind { Some(t) } else { None })
    }
}

fn above(f: &mut Formatter, comments: &[String], indent: &str) -> fmt::Result {
    // a comment with several lines can only come from a program
    comments.iter().flat_map(|c| c.split('\n')).try_for_each(|c| writeln!(f, "{indent}#{}", c.trim_end()))
}

/// The lines of `text` with the comments around it.
fn around(f: &mut Formatter, c: &Comments, indent: &str, text: &str) -> fmt::Result {
    above(f, &c.above, indent)?;
    write!(f, "{indent}{text}")?;
    c.after.iter().try_for_each(|c| write!(f, "  #{}", c.replace('\n', " ").trim_end()))?;
    writeln!(f)
}

impl Display for Placement {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        around(f, &self.comments, "", &format!("place {} on {}:", self.function, self.on))?;
        self.lines.iter().try_for_each(|l| around(f, &l.comments, "  ", &l.kind.to_string()))?;
        above(f, &self.end, "")
    }
}

impl Display for LineKind {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            LineKind::Divide { levels, what } => write!(f, "{}: {what}", join(levels, ",")),
            LineKind::Order { axis, levels } => write!(f, "{axis} → ({})", join(levels, "·")),
            LineKind::Change { values, to } => write!(f, "{} → {to}", join(values, ", ")),
            LineKind::Time(t) => t.fmt(f),
        }
    }
}

impl Display for InTurn {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{TIME}: {}:{}", self.axis, self.pieces)?;
        self.ahead.map_or(Ok(()), |n| write!(f, " {AHEAD}={n}"))
    }
}

impl Display for ValueRef {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str(&join(&self.0, "."))
    }
}

impl Display for Target {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Target::Whole => f.write_str("whole"),
            Target::Over { levels, axis } => write!(f, "{}: {}", join(levels, ","), axis.as_ref().map_or("whole", |a| a.as_str())),
        }
    }
}

impl Display for LevelRef {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.name.fmt(f)
    }
}

impl Display for What {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            What::Axis(a) => a.fmt(f),
            What::Axes(all) => write!(f, "({})", join(all, " · ")),
            What::Inputs(all) => f.write_str(&join(all, ", ")),
            What::Blocks(a, sizes) => write!(f, "{a} ({})", join(sizes, "·")),
        }
    }
}

impl Display for Part {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.axis.fmt(f)?;
        self.pieces.map_or(Ok(()), |n| write!(f, ":{n}"))
    }
}

impl Display for InputAxis {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}.{}", join(&self.input, "."), self.axis)
    }
}
