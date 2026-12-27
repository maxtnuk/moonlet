use crate::dtype::Elem;
use crate::ops::{Kind, Op};
use crate::system::Placed;
use smol_str::SmolStr;
use std::collections::HashSet;
use std::fmt;

/// One name (axis, level, instruction name, or one part of a value name): Unicode letters, digits and `_` only, never empty.
///
/// A name of up to 23 bytes, as almost all are, needs no memory of its own, so it is cheap to clone.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Name(SmolStr);

impl Name {
    pub fn new(s: &str) -> Option<Name> {
        (!s.is_empty() && s.chars().all(Name::allows)).then(|| Name(s.into()))
    }
    /// A front end needs it to find where a name ends.
    pub fn allows(c: char) -> bool {
        c.is_alphanumeric() || c == '_'
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn binary(&self) -> BinaryName {
        BinaryName(self.0.clone())
    }
}

/// Name of a binary: [`Name`]s joined with dots (`chip`, `sw.node`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BinaryName(SmolStr);

impl BinaryName {
    pub fn new(s: &str) -> Option<BinaryName> {
        s.split('.').all(|p| Name::new(p).is_some()).then(|| BinaryName(s.into()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The binary that executes it is in [`crate::Placed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instr {
    pub id: InstrId,
    pub op: Op,
    /// The first one, if there are several.
    pub out: Value,
    /// The other results. Only some compute instructions have any, and [`Instr::outs`] gives all.
    pub more: Vec<Value>,
    /// Instructions that must finish first on the same device.
    pub after: Vec<InstrRef>,
    /// The lines inside of this one. A `loop` has one body, and every other instruction has none. **Provisional** (SPEC-PROVISIONAL 4).
    pub bodies: Vec<Body>,
}

/// Lines inside of an instruction, and what they give to it. **Provisional** (SPEC-PROVISIONAL 4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Body {
    /// In canonical order when read from text. An `after` in them names only lines of the same body.
    pub lines: Vec<Placed>,
    /// One value for each result of the instruction.
    pub yields: Vec<ValueName>,
}

/// What follows the `@` of a name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Layer {
    /// `m1@15`: layer 15.
    Number(usize),
    /// `m1@l`: the layer that the loop `l` is at. Only inside of that loop.
    Loop(Name),
}

impl From<usize> for Layer {
    fn from(n: usize) -> Layer {
        Layer::Number(n)
    }
}

impl Layer {
    /// `2` for `i` in round 2 of the loop `i`. The name of a loop stays if `number` does not know its round.
    pub fn in_rounds(&self, number: impl Fn(&Name) -> Option<usize>) -> Layer {
        match self {
            Layer::Loop(name) => number(name).map_or_else(|| self.clone(), Layer::Number),
            Layer::Number(_) => self.clone(),
        }
    }
}

/// In `load x[layer:4=0, h]`, in the order of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileAxis {
    /// `h`: all of it. The result has this axis, and says its size.
    All(Name),
    /// `layer:4=0`, or `layer:4=l` in the loop `l`: one entry. The result does not have the axis, so the line says its size.
    One { name: Name, size: usize, at: Layer },
}

/// `l:3`, `l:16..31`, or `i:8 ahead=2`: the name of a loop and the numbers that it goes through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rounds {
    pub name: Name,
    pub first: usize,
    pub count: usize,
    /// How many rounds can begin before a round has ended: 2 for `ahead=2`, and 0 if nothing is written.
    pub ahead: usize,
}

/// `h=embed`: in the first round, `name` is the value `first`; in every other one, what the round before yields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carry {
    pub name: ValueName,
    pub first: ValueName,
}

/// Instruction name `m1`, or `m1@15` (layer 15).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstrId {
    pub name: Name,
    pub layer: Option<Layer>,
}

/// Reference to another instruction: `chip:m1@15`, or `prep/cpu:m1` for one of another program of the file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstrRef {
    /// The name of the program that has the instruction. In an `after`, `None` means the same program.
    pub section: Option<Name>,
    pub binary: BinaryName,
    pub id: InstrId,
}

/// Value name `residual2@15.to1` = base `residual2`, layer 15, suffix `to1`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueName {
    pub base: Name,
    pub layer: Option<Layer>,
    pub suffix: Vec<Name>,
}

impl ValueName {
    /// `w@2` for `w@i` in round 2 of the loop `i`. See [`Layer::in_rounds`].
    pub fn in_rounds(&self, number: impl Fn(&Name) -> Option<usize>) -> ValueName {
        ValueName { layer: self.layer.as_ref().map(|l| l.in_rounds(number)), ..self.clone() }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub name: ValueName,
    pub ty: Type,
}

/// Without the name of the value: `{tok:8, hidden:4/chip} bf16 +node`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Type {
    pub axes: Vec<Axis>,
    pub elem: Elem,
    pub placement: Placement,
    /// `@node:0`: only the devices at these coordinates hold the value. Empty means all devices.
    pub owner: Vec<Coord>,
    /// `in scratch`: the memory of the device that the value is in (SPEC-PROVISIONAL 5). `None` for the default one.
    pub memory: Option<Name>,
}

impl Type {
    /// Whether some of the cells are only there so that all pieces have the same size.
    pub fn is_padded(&self) -> bool {
        self.axes.iter().any(|a| a.size.is_padded())
    }

    /// With the actual sizes: `{h:49/chip}` for `{h:49▹50/chip}`. No value has this type if they do not divide, but an input from outside has these cells.
    pub fn without_padding(&self) -> Type {
        Type { axes: self.axes.iter().map(|a| Axis { size: a.size.without_padding(), ..a.clone() }).collect(), ..self.clone() }
    }

    /// Whether each device has only a part of a sum.
    pub fn is_partial(&self) -> bool {
        self.placement.partial().next().is_some()
    }
}

/// One axis of a type: `kv:8/(node·chip.a)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Axis {
    pub name: Name,
    pub size: Size,
    /// The digits that split this axis, most significant first. Empty means not split.
    pub split: Vec<Digit>,
}

impl Axis {
    pub(crate) fn is_padded(&self) -> bool {
        self.size.is_padded()
    }

    /// An axis without a size cannot be shown to differ, so it counts as equal.
    pub(crate) fn agrees(&self, o: &Axis) -> bool {
        let size = match (self.size, o.size) {
            (Size::Unknown, _) | (_, Size::Unknown) => true,
            (a, b) => a == b,
        };
        size && self.split == o.split
    }

    /// Neither split nor padded.
    pub(crate) fn is_whole(&self) -> bool {
        self.split.is_empty() && !self.is_padded()
    }
}

/// The size of a whole axis, before it is split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    /// An axis written without a size: `tok`.
    Unknown,
    /// `ffn:16`.
    Exact(usize),
    /// `ffn:16▹18`: the actual size 16 padded to 18. Padded cells are always 0.
    Padded { actual: usize, to: usize },
    /// `tok:..4096`: known when the program starts, and at most 4096.
    UpTo(usize),
    /// `tok:..4096▹×8`: like [`Size::UpTo`], padded to the smallest multiple of 8 that fits.
    PaddedUpTo { max: usize, parts: usize },
}

impl Size {
    pub fn is_padded(self) -> bool {
        matches!(self, Size::Padded { .. } | Size::PaddedUpTo { .. })
    }

    /// If the size is known only when the program starts.
    pub fn bound(self) -> Option<usize> {
        match self {
            Size::UpTo(max) | Size::PaddedUpTo { max, .. } => Some(max),
            Size::Unknown | Size::Exact(_) | Size::Padded { .. } => None,
        }
    }
    /// Padding included. `None` if the text has no size, or if it is known only when the program starts ([`Size::bound`]).
    pub fn cells(self) -> Option<usize> {
        match self {
            Size::Exact(n) | Size::Padded { to: n, .. } => Some(n),
            Size::Unknown | Size::UpTo(_) | Size::PaddedUpTo { .. } => None,
        }
    }
    /// Like [`Size::cells`], but without the padding.
    pub fn actual(self) -> Option<usize> {
        match self {
            Size::Exact(n) | Size::Padded { actual: n, .. } => Some(n),
            Size::Unknown | Size::UpTo(_) | Size::PaddedUpTo { .. } => None,
        }
    }
    /// `16` for `16▹18`, and `..4096` for `..4096▹×8`.
    pub fn without_padding(self) -> Size {
        match self {
            Size::Padded { actual, .. } => Size::Exact(actual),
            Size::PaddedUpTo { max, .. } => Size::UpTo(max),
            Size::Unknown | Size::Exact(_) | Size::UpTo(_) => self,
        }
    }
    /// Padding included. This is what memory is reserved for. `None` if there is no size, or if it is too large.
    pub fn most(self) -> Option<usize> {
        match self {
            Size::Unknown => None,
            Size::Exact(n) | Size::Padded { to: n, .. } | Size::UpTo(n) => Some(n),
            Size::PaddedUpTo { max, parts, .. } => max.checked_next_multiple_of(parts),
        }
    }
}

/// A topology level (`chip`), or one digit of a level that is used as several (`chip.a`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Digit {
    pub level: Name,
    /// `None` means the whole level.
    pub part: Option<Part>,
}

/// Which digit of a level that is used as several: `a` is the outermost, as in the `split` line. The name says nothing about the count,
/// so two digits of the same count have different names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Part(u8);

impl Part {
    /// Counted from the outermost, which is 0. `None` if there are no more letters.
    pub fn new(place: usize) -> Option<Part> {
        u8::try_from(place).ok().filter(|n| *n < 26).map(Part)
    }

    /// The other way round: 0 for `a`.
    pub fn place(self) -> usize {
        self.0.into()
    }

    pub fn letter(self) -> char {
        (b'a' + self.0).into()
    }
}

impl Digit {
    pub(crate) fn whole(level: &Name) -> Digit {
        Digit { level: level.clone(), part: None }
    }

    /// `chip` overlaps `chip.a`, and `chip.a` does not overlap `chip.b`.
    pub(crate) fn overlaps(&self, o: &Digit) -> bool {
        self.level == o.level && (self.part == o.part || self.part.is_none() || o.part.is_none())
    }
}

/// One device coordinate: `node:0`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Coord {
    pub digit: Digit,
    pub index: usize,
}

/// Over which levels a value is the same, or a part of a sum. Written after the element type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    /// `^`: the same on every device. `^ +i` is that too, and a part of a sum over the rounds of these loops.
    Full(Vec<Digit>),
    /// `+node ^chip`: the levels that are not in `/` or `@`, each once. Empty if all are.
    Marks(Vec<Mark>),
}

impl Placement {
    /// The only right one (N1) if `levels` are all digits of the levels and `elsewhere` those in `/` and `@`: what is in neither and not
    /// `partial` is the same on all devices.
    pub fn of(levels: &[Digit], elsewhere: &[Digit], partial: &[Digit]) -> Placement {
        let on_level = |d: &Digit| levels.iter().any(|l| l.overlaps(d));
        if !elsewhere.iter().chain(partial).any(on_level) {
            return Placement::Full(partial.to_vec());
        }
        let mut marks: Vec<Mark> = vec![];
        for l in levels.iter().filter(|l| !elsewhere.iter().any(|d| d.overlaps(l))) {
            let sum = partial.iter().find(|d| d.overlaps(l));
            let mark = Mark { kind: if sum.is_some() { MarkKind::Partial } else { MarkKind::Replicated }, digit: sum.unwrap_or(l).clone() };
            if !marks.contains(&mark) {
                marks.push(mark);
            }
        }
        marks.extend(partial.iter().filter(|d| !on_level(d)).map(|d| Mark { kind: MarkKind::Partial, digit: d.clone() }));
        Placement::Marks(marks)
    }

    /// The digits in `+`, also those of loops.
    pub fn partial(&self) -> impl Iterator<Item = &Digit> {
        let rounds = if let Placement::Full(rounds) = self { &rounds[..] } else { &[] };
        rounds.iter().chain(self.marked(MarkKind::Partial))
    }

    /// The digits that are written with `^`.
    pub(crate) fn copied(&self) -> impl Iterator<Item = &Digit> {
        self.marked(MarkKind::Replicated)
    }

    fn marked(&self, kind: MarkKind) -> impl Iterator<Item = &Digit> {
        let marks = if let Placement::Marks(marks) = self { &marks[..] } else { &[] };
        marks.iter().filter(move |m| m.kind == kind).map(|m| &m.digit)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mark {
    pub kind: MarkKind,
    pub digit: Digit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkKind {
    /// `^d`: whole (replicated) over d.
    Replicated,
    /// `+d`: a partial sum over d.
    Partial,
}

/// A value that an instruction reads: `x[tok, hidden/chip]`, or only `x`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Operand {
    pub value: ValueName,
    pub axes: Vec<OperandAxis>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperandAxis {
    pub name: Name,
    pub split: Vec<Digit>,
}

/// The group that `group=` names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReduceGroup {
    /// `chip`, or `chip.a·chip.c` if the devices of a group differ only in these digits of it, the outermost first. Without `parts`, it is
    /// the whole level.
    Level { level: Name, parts: Vec<Part> },
    /// `chip[{0 1}{2 3}]`: one stage within a level, as groups of device numbers of that level.
    Stage { level: Name, sets: Vec<Vec<usize>> },
}

impl ReduceGroup {
    /// For devices that differ in `digits`, all of one level. `count` is how many digits the `split` line gives this level, and 0 without one.
    pub fn over(level: &Name, digits: &[Digit], count: usize) -> ReduceGroup {
        let mut parts: Vec<Part> = digits.iter().filter_map(|d| d.part).collect();
        parts.sort_unstable();
        parts.dedup();
        if parts.len() == count || parts.len() < digits.len() {
            parts.clear();
        }
        ReduceGroup::Level { level: level.clone(), parts }
    }

    /// The digits that the text names. A stage names the level.
    pub fn digits(&self) -> Vec<Digit> {
        match self {
            ReduceGroup::Level { level, parts } if !parts.is_empty() => parts.iter().map(|p| Digit { level: level.clone(), part: Some(*p) }).collect(),
            ReduceGroup::Level { level, .. } | ReduceGroup::Stage { level, .. } => vec![Digit::whole(level)],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
}

/// `chip from=0 to=1`: where a `send` moves along one digit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hop {
    pub digit: Digit,
    pub from: usize,
    pub to: usize,
}

/// The condition on the new axis of a rename. There are two ways to write it and both are kept as written (whether to merge them is undecided).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Range {
    /// `{tok → t:tok ≤ tok}`.
    UpTo(Bound),
    /// `{tok → t:tok | same req(tok, t) ∧ t ≤ tok}`.
    Where(Vec<Cond>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cond {
    /// `same req(tok, t)`: positions on the two axes belong to the same `dim`. `new_first` means it was written `(t, tok)`.
    Same { dim: Name, new_first: bool },
    /// `t ≤ tok`.
    UpTo(Bound),
}

/// The last position that a rename lets an axis see. It is included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    /// `tok`.
    Axis(Name),
    /// `slot[tok]`: a table looked up by an axis.
    Table { table: Name, axis: Name },
}

impl Body {
    /// The values from outside that the lines and the `yield` read. What the loop has in `carry` is not from outside.
    pub(crate) fn reads(&self, carry: &[Carry]) -> Vec<&ValueName> {
        let made = self.lines.iter().flat_map(|p| p.instr.outs()).map(|o| &o.name);
        let own: HashSet<&ValueName> = made.chain(carry.iter().map(|c| &c.name)).collect();
        self.lines.iter().flat_map(|p| p.instr.reads()).chain(&self.yields).filter(|v| !own.contains(v)).collect()
    }
}

impl Instr {
    /// In the order of the text.
    pub fn outs(&self) -> impl Iterator<Item = &Value> + Clone {
        std::iter::once(&self.out).chain(&self.more)
    }

    /// The values that it reads, also in the lines inside of it, without those that are made there.
    pub fn reads(&self) -> Vec<&ValueName> {
        let carry = if let Kind::Loop { carry, .. } = self.op.kind() { carry } else { &[] };
        self.op.inputs().into_iter().chain(self.bodies.iter().flat_map(|b| b.reads(carry))).collect()
    }

    /// `after(chip:ld1, chip:ld2)`: what it waits for, and `more`. `read` are the makers of what it reads, in that order, which a line keeps if it
    /// waits for nothing else.
    pub(crate) fn waiting_for(&self, more: &[InstrRef], read: &[InstrRef]) -> Vec<InstrRef> {
        let all = || self.after.iter().chain(more);
        let from = if self.after.iter().all(|r| read.contains(r)) { read.iter().filter(|r| all().any(|x| x == *r)).collect() } else { all().collect::<Vec<_>>() };
        from.iter().enumerate().filter(|(k, r)| !from[..*k].contains(r)).map(|(_, r)| (*r).clone()).collect()
    }

    /// The values that a loop carries, under the names that they have inside of it. They have the types of the results (LP4). None for other
    /// instructions.
    pub fn carried(&self) -> Vec<Value> {
        let Kind::Loop { carry, .. } = self.op.kind() else { return vec![] };
        carry.iter().zip(self.outs()).map(|(c, o)| Value { name: c.name.clone(), ty: o.ty.clone() }).collect()
    }

    /// How many lines of text it takes.
    pub(crate) fn height(&self) -> usize {
        1 + self.bodies.iter().map(|b| b.lines.iter().map(|p| p.instr.height()).sum::<usize>() + 1).sum::<usize>()
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Display for BinaryName {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(0 => Some('a'); "the outermost")]
    #[test_case(25 => Some('z'); "the last letter")]
    #[test_case(26 => None; "no letter is left")]
    #[test_case(256 => None; "more than a byte")]
    fn letters_of_digits(place: usize) -> Option<char> {
        let p = Part::new(place)?;
        assert_eq!(p.place(), place);
        Some(p.letter())
    }

    #[test]
    fn a_name_has_letters_digits_and_underscores() {
        for good in ["a", "_", "0", "up_proj", "축", "é2"] {
            assert_eq!(Name::new(good).map(|n| n.to_string()).as_deref(), Some(good));
        }
        for bad in ["", "a.b", "a b", "a-b", "a:1", "⟨"] {
            assert_eq!(Name::new(bad), None, "{bad}");
        }
    }

    /// With the digits of 2 levels, of which `chip` is divided.
    #[test_case("", "" => "f32 ^"; "the same everywhere")]
    #[test_case("", "i" => "f32 ^ +i"; "a part of the sum over the rounds")]
    #[test_case("node", "" => "f32 ^chip.a ^chip.b"; "the other level")]
    #[test_case("node", "i" => "f32 ^chip.a ^chip.b +i"; "the loop comes last")]
    #[test_case("chip.b i", "" => "f32 ^node ^chip.a"; "pieces of a loop say nothing of levels")]
    #[test_case("i", "" => "f32 ^"; "only pieces of a loop")]
    #[test_case("node", "chip" => "f32 +chip"; "a level for both of its digits")]
    #[test_case("", "chip.b" => "f32 ^node ^chip.a +chip.b"; "in the order of the levels")]
    #[test_case("node chip.a chip.b", "" => "f32"; "nothing is left")]
    fn the_right_marks(elsewhere: &str, partial: &str) -> String {
        let digits = |s: &str| s.split_whitespace().map(|d| format!("{{}} f32 +{d}").parse::<Type>().unwrap().placement.partial().next().unwrap().clone()).collect::<Vec<_>>();
        let placement = Placement::of(&digits("node chip.a chip.b"), &digits(elsewhere), &digits(partial));
        let ty = Type { placement, .."{} f32".parse::<Type>().unwrap() };
        ty.to_string().trim_start_matches("{} ").to_string()
    }

    /// In round 2 of the loop `i`.
    #[test_case("w@i.a" => "w@2.a"; "of the loop")]
    #[test_case("w@j" => "w@j"; "of a loop whose round is not known")]
    #[test_case("w@7" => "w@7"; "a number")]
    #[test_case("w" => "w"; "none")]
    fn names_in_a_round(v: &str) -> String {
        v.parse::<ValueName>().unwrap().in_rounds(|n| (n.as_str() == "i").then_some(2)).to_string()
    }

    /// The names are those inside of the loop, the types those of the results. Only the first results are carried.
    #[test_case("loop i:2 carry a=x, b=w → p : {h:4} f64 ^, q : {h:8} f64 ^, r : {h:2} f64 ^" => vec!["a : {h:4} f64 ^", "b : {h:8} f64 ^"]; "two of three results")]
    #[test_case("loop i:2 → p : {h:4} f64 ^" => Vec::<String>::new(); "nothing")]
    fn what_a_loop_carries(head: &str) -> Vec<String> {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:lp1: {head}\n    chip:e1: position axis=h → y : {{h:4}} i32 ^\n    yield y\n  return p\n");
        let s = crate::System::parse("t", &text).unwrap();
        s.program.instrs[0].instr.carried().iter().map(|v| format!("{} : {}", v.name, v.ty)).collect()
    }

    /// Of a level with `count` digits; 0 is one without a `split` line.
    #[test_case("chip", 0 => "chip"; "a level that is not divided")]
    #[test_case("chip", 2 => "chip"; "all of a level")]
    #[test_case("chip.b", 2 => "chip.b"; "one of two")]
    #[test_case("chip.b·chip.a", 2 => "chip"; "both of two")]
    #[test_case("chip.c·chip.a", 3 => "chip.a·chip.c"; "in the order of the level")]
    fn how_a_group_is_named(digits: &str, count: usize) -> String {
        let digits: Vec<Digit> = digits.split('·').map(|d| match d.split_once('.') {
            Some((level, part)) => Digit { level: Name::new(level).unwrap(), part: Part::new(usize::from(part.as_bytes()[0] - b'a')) },
            None => Digit::whole(&Name::new(d).unwrap()),
        }).collect();
        ReduceGroup::over(&Name::new("chip").unwrap(), &digits, count).to_string()
    }

    /// With padding, and without.
    #[test_case(Size::Exact(7) => (Some(7), Some(7)); "exact")]
    #[test_case(Size::Padded { actual: 5, to: 8 } => (Some(8), Some(5)); "padded")]
    #[test_case(Size::UpTo(10) => (None, None); "a bound is not a size")]
    #[test_case(Size::PaddedUpTo { max: 10, parts: 4 } => (None, None); "a padded bound is not a size")]
    #[test_case(Size::Unknown => (None, None); "not said")]
    fn cells_and_actual_cells(size: Size) -> (Option<usize>, Option<usize>) {
        (size.cells(), size.actual())
    }

    #[test_case(Size::Unknown => None; "no size")]
    #[test_case(Size::Exact(7) => Some(7); "exact")]
    #[test_case(Size::Padded { actual: 5, to: 8 } => Some(8); "padding counts")]
    #[test_case(Size::UpTo(10) => Some(10); "an upper bound")]
    #[test_case(Size::PaddedUpTo { max: 10, parts: 4 } => Some(12); "the next multiple")]
    #[test_case(Size::PaddedUpTo { max: 8, parts: 4 } => Some(8); "already a multiple")]
    #[test_case(Size::PaddedUpTo { max: usize::MAX, parts: 2 } => None; "too large")]
    fn the_most_cells(size: Size) -> Option<usize> {
        size.most()
    }
}
