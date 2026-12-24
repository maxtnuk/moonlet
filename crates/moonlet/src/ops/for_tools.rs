//! What tools want to know of an instruction, besides what it does to axes. Nothing here has a say in whether a program is right:
//! the verifier does not read it, and a file cannot write it.

/// The answers of one instruction. Without them, everything still works, but the tools know less.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ForTools {
    /// For estimates of time (`moonlet-cost`). Asked only of what a device computes alone.
    pub muls: Muls,
    /// Whether no number of the result is rounded, given what is read: they are only moved, picked or negated. Otherwise they count
    /// as computed. [`Kind::Load`](super::Kind::Load), `Send`, `Move` and `Loop` say what they do, so nobody asks them.
    ///
    /// This is about digits: `moonlet same` leaves room for the rounding of every element type that something is computed in. It is not
    /// the same as `cells_of`: `rotate_half` rounds nothing but changes signs, and `convert` keeps the cells but rounds them.
    pub exact: bool,
    /// The operand (counted from 0) whose cells the result has, maybe in other places, fewer of them, converted, or with padding,
    /// if nothing else decides what is in them. `None` if they are computed, or if another operand has a say, as the ids of a `lookup`.
    ///
    /// This is about origin: `--random` finds out with it which inputs are numbers of rows. As for `exact`, `load`, `send`, `move`
    /// and `loop` are not asked.
    pub cells_of: Option<usize>,
    /// The operand (counted from 0) of which one cell is read for every cell of the result, and another operand says which, as the
    /// table of a `lookup`. `None` if all of it is read, or if `cells_of` says it already. For estimates of time, as `muls`.
    pub picked_from: Option<usize>,
    /// How `moonlet compile` can do the same if the axis that must be whole is split. `None` if that is not possible, or not known.
    pub parts: Option<InParts>,
}

/// The cells of the only operand, as they are.
pub(super) const MOVED: ForTools = ForTools { muls: Muls::None, exact: true, cells_of: Some(0), picked_from: None, parts: None };

/// Two instructions that take the place of one whose axis is split: every device sums up something of its own piece, the partial
/// sums are reduced, and with the sum every device computes its piece of the result.
///
/// `y = rmsnorm x over=a eps=e` becomes `s = sumsq x over=a`, a reduction of `s`, and `y = rmsnorm_apply x, s over=a eps=e`.
/// So the first attribute is the axis. `sum` reads the same and has only that attribute. `apply` also reads the sum, and has the
/// same attributes. If it needs the size of the whole axis, that is in the type of what it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InParts {
    pub sum: &'static str,
    pub apply: &'static str,
    /// What the name of the sum ends in: `ss` for `y.ss`.
    pub suffix: &'static str,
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
