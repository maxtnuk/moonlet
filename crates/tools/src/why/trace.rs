//! Follows one digit of a type through a program: back to the lines that made it, and on to those that cannot do with it.
//!
//! ```text
//! m2:  matmul wide[tok, ffn/core], down[ffn/core, hidden] contract=ffn → y.p : {…} +core     where +core comes from: a sum over ffn
//! ar1: all_reduce y.p → y : {…} ^                                                            the line in question
//! e2:  silu y[tok, hidden] → z                                                               does it do with y.p instead?
//! ```
//!
//! Nothing here knows an instruction by its name. A digit can be at only one place of a value, so where it is before and after a line
//! says what the line does with it: an axis that is still split is kept, and one whose digit became a `+` is summed. What a later line
//! would do with the value as it was before the communication is asked of [`moonlet::Op::infer_result`], which is what the verifier uses.
//!
//! The lines of a loop over pieces come after the line of the loop, and a value goes in and out of the rounds through what the loop
//! carries and yields. The name of the loop is a digit too, but not one of a device: it is never what is asked about.

use moonlet::ops::{AxisRule, Kind};
use moonlet::verify::{Expected, Levels, State};
use moonlet::{Carry, Digit, Mark, MarkKind, Name, Op, Operand, OperandAxis, Placed, Placement, Rounds, Type, ValueName};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The lines of one program that has no loops over layers.
pub struct Lines<'a> {
    pub all: Vec<Line<'a>>,
    returns: &'a [ValueName],
    levels: &'a Levels,
    /// What a name means in a loop, or outside of all of them. Two loops can use the same names.
    names: HashMap<(Option<usize>, &'a ValueName), At>,
    /// The lines that read a value, in their order.
    readers: HashMap<At, Vec<usize>>,
}

pub struct Line<'a> {
    pub placed: &'a Placed,
    /// The loop that it is in, as a place in [`Lines::all`].
    pub inside: Option<usize>,
}

/// A value: the line that makes or carries it, and which one of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct At {
    pub line: usize,
    of: Of,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Of {
    /// What a loop carries, as its lines see it.
    Carried(usize),
    Result(usize),
}

/// Where a digit is in a type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Held {
    /// `+core`
    Part,
    /// `tok:8/core`
    Piece(Name),
}

/// Lines that do not change what is missing. All numbers are places in [`Lines::all`].
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Way {
    /// Computation that keeps an axis split, with the names of the axis before and after.
    pub keep: Vec<(usize, Name, Name)>,
    /// Communication over other links, computation with partial sums, and loops out of which the value comes.
    pub pass: Vec<usize>,
}

/// Where the digit comes from.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Made {
    /// The lines that sum over an axis that is split.
    pub sums: Vec<(usize, Name)>,
    pub way: Way,
    pub starts: Vec<(usize, Start)>,
}

/// The line before which nothing is split over the digit.
#[derive(Debug, PartialEq, Eq)]
pub enum Start {
    /// Every device reads its piece of the axis from outside.
    Loads(Name),
    /// Every device has all of the value and reads only its piece.
    Cuts(Name, ValueName),
    /// The result has pieces, but no input has.
    Makes(Name),
    /// Nothing says where it comes from.
    Unknown,
}

/// What becomes of the value after the communication.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Needed {
    pub ends: Vec<End>,
    pub way: Way,
}

/// The last thing that can be said about one way. The number is the line.
#[derive(Debug, PartialEq, Eq)]
pub enum End {
    /// It does not work with a partial sum.
    Complete(usize),
    /// The definition says that this axis must be whole.
    Whole(usize, Name),
    /// It sums over the axis. With pieces, that would be a partial sum.
    Sums(usize, Name),
    /// It reads only the piece that the device had before, or in every round a piece of that.
    OwnPiece(usize, Name, ValueName),
    /// It reads this piece, which is not of what the device had before.
    OtherPiece(usize, String, ValueName),
    /// It does not work with pieces of the axis, and this is what the verifier would say.
    Refused(usize, Name, String),
    /// A loop carries it from round to round under the first name, and begins with this other value, which is not split or partial. They must
    /// be alike.
    BeginsWith(usize, ValueName, Box<ValueName>),
    /// The same, but the other value is what its rounds yield.
    GoesOnWith(usize, ValueName, Box<ValueName>),
    /// A loop puts its rounds together along this axis, which it can only do if the pieces of the devices are not inside of a round.
    Joins(usize, Name),
    /// The rules do not say what it does with pieces.
    Unknown(usize),
    Returned(ValueName),
    Unread(ValueName),
}

/// Where the digit `d` is.
pub fn held(ty: &Type, d: &Digit) -> Option<Held> {
    if State::of(ty).partial.contains(d) {
        return Some(Held::Part);
    }
    ty.axes.iter().find(|a| a.split.contains(d)).map(|a| Held::Piece(a.name.clone()))
}

/// The type `ty`, but with the digit `d` where `like` has it. The digits of an axis keep the order that they have there.
pub fn undone(ty: &Type, like: &Type, d: &Digit) -> Type {
    let mut out = ty.clone();
    out.axes.iter_mut().for_each(|a| a.split.retain(|e| e != d));
    match held(like, d) {
        Some(Held::Part) => {
            let partial = State::of(&out).partial.into_iter().filter(|e| e != d).chain([d.clone()]).collect();
            out.placement = marks(partial);
        }
        Some(Held::Piece(name)) => {
            let order = like.axes.iter().find(|a| a.name == name).map_or(&[][..], |a| &a.split);
            out.axes.iter_mut().filter(|a| a.name == name).for_each(|a| a.split = with(&a.split, order, d));
        }
        None => {}
    }
    out
}

/// `split` and `d`, in this order.
fn with(split: &[Digit], order: &[Digit], d: &Digit) -> Vec<Digit> {
    let mut out: Vec<Digit> = split.iter().filter(|e| !order.contains(e)).cloned().collect();
    out.extend(order.iter().filter(|e| *e == d || split.contains(e)).cloned());
    out
}

fn marks(partial: Vec<Digit>) -> Placement {
    Placement::Marks(partial.into_iter().map(|digit| Mark { kind: MarkKind::Partial, digit }).collect())
}

/// What the line gets of an operand: a device can read a piece of what it has.
fn read(x: &Operand, ty: &Type) -> Type {
    let mut ty = ty.clone();
    for r in &x.axes {
        ty.axes.iter_mut().filter(|a| a.name == r.name).for_each(|a| a.split = r.split.clone());
    }
    ty
}

impl<'a> Lines<'a> {
    pub fn new(program: impl IntoIterator<Item = &'a Placed>, returns: &'a [ValueName], levels: &'a Levels) -> Lines<'a> {
        let mut lines = Lines { all: vec![], returns, levels, names: HashMap::new(), readers: HashMap::new() };
        program.into_iter().for_each(|p| lines.add(p, None));
        for k in 0..lines.all.len() {
            let read: HashSet<At> = lines.all[k].placed.instr.op.inputs().into_iter().filter_map(|x| lines.read_by(k, x)).collect();
            read.into_iter().for_each(|v| lines.readers.entry(v).or_default().push(k));
        }
        lines
    }

    fn add(&mut self, p: &'a Placed, inside: Option<usize>) {
        let line = self.all.len();
        self.all.push(Line { placed: p, inside });
        self.names.extend(p.instr.outs().enumerate().map(|(n, o)| ((inside, &o.name), At { line, of: Of::Result(n) })));
        if let Kind::Loop { carry, .. } = p.instr.op.kind() {
            self.names.extend(carry.iter().enumerate().map(|(n, c)| ((Some(line), &c.name), At { line, of: Of::Carried(n) })));
        }
        p.instr.bodies.iter().flat_map(|b| &b.lines).for_each(|l| self.add(l, Some(line)));
    }

    /// What a name means to the lines in this loop.
    fn named(&self, v: &ValueName, inside: Option<usize>) -> Option<At> {
        self.names.get(&(inside, v)).copied().or_else(|| self.named(v, self.all[inside?].inside))
    }

    /// What line number `k` reads under this name.
    pub fn read_by(&self, k: usize, v: &ValueName) -> Option<At> {
        self.named(v, self.all[k].inside)
    }

    /// The first result of a line.
    pub fn made_by(&self, k: usize) -> At {
        At { line: k, of: Of::Result(0) }
    }

    /// What a loop carries has the type of the result (LP4).
    pub fn ty(&self, at: At) -> &'a Type {
        let (Of::Carried(n) | Of::Result(n)) = at.of;
        &self.all[at.line].placed.instr.outs().nth(n).expect("the line has it").ty
    }

    fn name(&self, at: At) -> &'a ValueName {
        let i = &self.all[at.line].placed.instr;
        match (at.of, i.op.kind()) {
            (Of::Carried(n), Kind::Loop { carry, .. }) => &carry[n].name,
            (Of::Carried(n) | Of::Result(n), _) => &i.outs().nth(n).expect("the line has it").name,
        }
    }

    /// The loops around a line, the innermost first.
    pub fn around(&self, k: usize) -> impl Iterator<Item = (usize, &'a Rounds)> {
        let loops = std::iter::successors(self.all[k].inside, |l| self.all[*l].inside);
        loops.filter_map(|l| if let Kind::Loop { rounds, .. } = self.all[l].placed.instr.op.kind() { Some((l, rounds)) } else { None })
    }

    /// The rounds of the digit, if it is that of a loop around line number `k` and not one of a device.
    pub fn rounds(&self, k: usize, d: &Digit) -> Option<&'a Rounds> {
        self.around(k).map(|(_, r)| r).find(|r| d.part.is_none() && r.name == d.level)
    }

    /// How many pieces a digit makes for line number `k`.
    pub fn count(&self, k: usize, d: &Digit) -> Option<usize> {
        self.rounds(k, d).map_or_else(|| self.levels.count(d), |r| Some(r.count))
    }

    /// What the rounds of a loop yield for its result number `n`.
    fn yielded(&self, k: usize, n: usize) -> Option<At> {
        self.named(self.all[k].placed.instr.bodies.first()?.yields.get(n)?, Some(k))
    }

    /// The lines that read a value, and the loops that begin with it.
    pub fn readers(&self, v: At) -> impl Iterator<Item = usize> {
        self.readers.get(&v).into_iter().flatten().copied()
    }

    /// The loop whose rounds yield a value.
    pub fn yielder(&self, v: At) -> Option<usize> {
        let k = self.all[v.line].inside.filter(|_| matches!(v.of, Of::Result(_)))?;
        self.all[k].placed.instr.bodies.iter().flat_map(|b| &b.yields).any(|y| self.named(y, Some(k)) == Some(v)).then_some(k)
    }

    pub fn returned(&self, v: At) -> bool {
        self.returns.iter().any(|r| self.named(r, None) == Some(v))
    }

    /// How the value `x` came to have the digit `d`.
    pub fn back(&self, x: At, d: &Digit) -> Made {
        let mut out = Made::default();
        let (mut open, mut seen) = (vec![x], HashSet::from([x]));
        while let Some(v) = open.pop() {
            let (k, ty) = (v.line, self.ty(v));
            let op = &self.all[k].placed.instr.op;
            let Some(after) = held(ty, d) else { continue };
            if let Kind::Loop { carry, .. } = op.kind() {
                // out of the last round, or from the one before, or from outside
                let (n, first) = match v.of {
                    Of::Carried(n) => (n, self.read_by(k, &carry[n].first)),
                    Of::Result(n) => (n, None),
                };
                if let Of::Result(_) = v.of {
                    out.way.pass.push(k);
                }
                open.extend(self.yielded(k, n).into_iter().chain(first).filter(|v| seen.insert(*v)));
                continue;
            }
            let start = |piece: fn(Name) -> Start| if let Held::Piece(a) = &after { piece(a.clone()) } else { Start::Unknown };
            let alone = match op.kind() {
                Kind::Load { .. } => Some(start(Start::Loads)),
                Kind::Move { .. } => Some(start(Start::Makes)),
                Kind::Loop { .. } | Kind::Compute | Kind::Collective(_) | Kind::Send { .. } => None,
            };
            if let Some(s) = alone {
                out.starts.push((k, s));
                continue;
            }
            let mut found = false;
            for (o, at) in op.operands().iter().filter_map(|o| Some((o, self.read_by(k, &o.value)?))) {
                let whole = self.ty(at);
                let Some(before) = held(&read(o, whole), d) else { continue };
                found = true;
                match (&before, &after) {
                    (Held::Piece(a), Held::Part) => out.sums.push((k, a.clone())),
                    (Held::Piece(a), Held::Piece(b)) if matches!(op.kind(), Kind::Compute) => out.way.keep.push((k, a.clone(), b.clone())),
                    _ => out.way.pass.push(k),
                }
                match before {
                    Held::Piece(a) if held(whole, d).is_none() => out.starts.push((k, Start::Cuts(a, o.value.clone()))),
                    _ if seen.insert(at) => open.push(at),
                    _ => {}
                }
            }
            if !found {
                out.starts.push((k, start(Start::Makes)));
            }
        }
        out.sums.sort();
        out.sums.dedup();
        out.starts.sort_by_key(|s| s.0);
        out.starts.dedup();
        out.way.sort();
        out
    }

    /// What needs the value `y` as it is, and not as `before`, which is its type with the digit `d` where it was before the communication.
    pub fn on(&self, y: At, before: Type, d: &Digit) -> Needed {
        // the values that would be another ones, with the types that they would have
        let mut other = BTreeMap::from([(y, before)]);
        // a round reads what the one before yielded, so the lines are gone through until nothing changes; every time, a value more does
        for _ in 0..=self.names.len() {
            let (next, out) = self.once(y, &other, d);
            if next == other {
                return out;
            }
            other = next;
        }
        self.once(y, &other, d).1
    }

    /// Goes through all lines once with these other values: which ones there are then, and what is known about the lines.
    fn once(&self, y: At, other: &BTreeMap<At, Type>, d: &Digit) -> (BTreeMap<At, Type>, Needed) {
        let (mut all, mut out) = (other.clone(), Needed::default());
        // the line in question would not be there
        for (k, l) in self.all.iter().enumerate().filter(|(k, _)| *k != y.line) {
            let i = &l.placed.instr;
            if let Kind::Loop { rounds, carry } = i.op.kind() {
                self.through(k, rounds, carry, &mut all, &mut out, d);
                continue;
            }
            let read = |o: &Operand| self.read_by(k, &o.value).and_then(|v| all.get(&v));
            if !i.op.operands().iter().any(|o| read(o).is_some()) {
                continue;
            }
            let types = if let Kind::Compute = i.op.kind() {
                match self.instead(k, &all, d) {
                    Ok(types) => types,
                    Err(end) => {
                        out.ends.push(end);
                        continue;
                    }
                }
            } else {
                out.way.pass.push(k);
                i.op.operands().iter().find_map(read).map(|x| undone(&i.out.ty, x, d)).into_iter().collect()
            };
            if let Kind::Compute = i.op.kind() {
                let before = i.op.operands().iter().find_map(|o| held(read(o)?, d));
                match (before, types.iter().find_map(|t| held(t, d))) {
                    (Some(Held::Piece(a)), Some(Held::Piece(b))) => out.way.keep.push((k, a, b)),
                    (Some(Held::Piece(a)), Some(Held::Part)) => {
                        out.ends.push(End::Sums(k, a));
                        continue;
                    }
                    (Some(Held::Part), Some(Held::Part)) => out.way.pass.push(k),
                    _ => {
                        out.ends.push(End::Unknown(k));
                        continue;
                    }
                }
            }
            for (n, ty) in types.into_iter().enumerate().take(i.outs().count()).filter(|(_, t)| held(t, d).is_some()) {
                all.insert(At { line: k, of: Of::Result(n) }, ty);
            }
        }
        for v in all.keys().copied().filter(|v| matches!(v.of, Of::Result(_))) {
            if self.returned(v) {
                out.ends.push(End::Returned(self.name(v).clone()));
            } else if self.readers(v).next().is_none() && self.yielder(v).is_none() {
                out.ends.push(End::Unread(self.name(v).clone()));
            }
        }
        out.way.sort();
        (all, out)
    }

    /// The same for the line of a loop: what it carries, and its results.
    fn through(&self, k: usize, rounds: &Rounds, carry: &[Carry], all: &mut BTreeMap<At, Type>, out: &mut Needed, d: &Digit) {
        for (n, o) in self.all[k].placed.instr.outs().enumerate() {
            let next = self.yielded(k, n);
            let yields = next.and_then(|v| all.get(&v)).cloned();
            let mut like = yields.clone();
            if let Some(c) = carry.get(n) {
                let first = self.read_by(k, &c.first).and_then(|v| all.get(&v)).cloned();
                let differs = match (&first, &yields, next) {
                    (None, Some(_), _) => Some(End::BeginsWith(k, c.name.clone(), c.first.clone().into())),
                    (Some(_), None, Some(v)) => Some(End::GoesOnWith(k, c.name.clone(), self.name(v).clone().into())),
                    _ => None,
                };
                out.ends.extend(differs);
                if let Some(x) = first.or(yields.clone()) {
                    all.insert(At { line: k, of: Of::Carried(n) }, undone(&o.ty, &x, d));
                }
            } else if let Some(a) = like.as_ref().and_then(|ty| ty.axes.iter().find(|a| a.split.iter().rev().skip(1).any(|e| e.level == rounds.name))) {
                out.ends.push(End::Joins(k, a.name.clone()));
                like = None;
            }
            if let Some(x) = like {
                out.way.pass.push(k);
                all.insert(At { line: k, of: Of::Result(n) }, undone(&o.ty, &x, d));
            }
        }
    }

    /// The types that the results of line `k` would have if it read these values with other types, or why it cannot.
    fn instead(&self, k: usize, other: &BTreeMap<At, Type>, d: &Digit) -> Result<Vec<Type>, End> {
        let i = &self.all[k].placed.instr;
        let round = |d: &&Digit| self.rounds(k, d).is_some();
        let (mut op, mut types, mut at) = (i.op.clone(), vec![], None);
        for o in op.operands_mut() {
            let Some(v) = self.read_by(k, &o.value) else { return Err(End::Unknown(k)) };
            let ty = other.get(&v).unwrap_or(self.ty(v));
            if other.contains_key(&v) {
                at = at.or(held(ty, d));
                for (r, a) in o.axes.iter_mut().zip(&ty.axes).filter(|(_, a)| a.split.contains(d)) {
                    if r.split.contains(d) {
                        let own = r.split.strip_prefix(&a.split[..]).is_some_and(|more| more.iter().all(|d| round(&d)));
                        let piece = OperandAxis { name: r.name.clone(), split: r.split.clone() };
                        return Err(if own { End::OwnPiece(k, a.name.clone(), o.value.clone()) } else { End::OtherPiece(k, piece.to_string(), o.value.clone()) });
                    }
                    // a round takes its piece of what the device has
                    let more = r.split.iter().filter(|d| round(d) && !a.split.contains(d)).cloned();
                    r.split = a.split.iter().cloned().chain(more).collect();
                }
            }
            types.push(ty);
        }
        // what a round cuts is read as if it had been made so
        let cut = |o: &Operand, ty: &Type| {
            let mut ty = ty.clone();
            for (r, a) in o.axes.iter().zip(&mut ty.axes) {
                if r.split.strip_prefix(&a.split[..]).is_some_and(|more| more.iter().all(|d| round(&d))) {
                    a.split = r.split.clone();
                }
            }
            ty
        };
        let transfer = |op: &Op| {
            let types: Vec<Type> = op.operands().iter().zip(&types).map(|(o, ty)| cut(o, ty)).collect();
            op.infer_result(&types.iter().collect::<Vec<_>>())
        };
        let Some(at) = at else { return Err(End::Unknown(k)) };
        let mut t = transfer(&op);
        if let (false, Held::Piece(axis)) = (t.broken.is_empty(), &at) {
            // an operand of which every device has all can be read in the same pieces
            let split = op.operands().iter().flat_map(|o| &o.axes).find(|r| r.name == *axis && r.split.contains(d)).map(|r| r.split.clone());
            let whole = |r: &&mut OperandAxis| r.name == *axis && split.as_ref().is_some_and(|s| r.split.iter().eq(s.iter().filter(|e| *e != d)));
            let mut again = false;
            for r in op.operands_mut().iter_mut().flat_map(|o| &mut o.axes).filter(whole) {
                r.split = split.clone().unwrap_or_default();
                again = true;
            }
            if again {
                t = transfer(&op);
            }
        }
        if let Held::Part = at {
            if !t.broken.is_empty() {
                return Err(End::Complete(k));
            }
        } else if let (Held::Piece(axis), Some(r)) = (&at, t.broken.first()) {
            let whole = i.op.def().definition().is_some_and(|def| def.axis_rule(&i.op, axis) == AxisRule::Whole);
            return Err(if whole { End::Whole(k, axis.clone()) } else { End::Refused(k, axis.clone(), r.detail.clone()) });
        }
        let first = match t.expected {
            Some(Expected::Exact(s) | Expected::Pad { state: s, .. }) => s,
            Some(Expected::Regrouped { state, read, made }) => match (state.regrouped(&read, &made, &|d| self.count(k, d)), at) {
                (Ok(s), _) => s,
                (Err(why), Held::Piece(axis)) => return Err(End::Refused(k, axis, why.to_string())),
                (Err(_), Held::Part) => return Err(End::Unknown(k)),
            },
            Some(Expected::Load | Expected::Stated { .. } | Expected::Stage { .. } | Expected::Outside(_)) | None => return Err(End::Unknown(k)),
        };
        let states = std::iter::once(first).chain(t.more);
        Ok(i.outs().zip(states).map(|(o, s)| Type { axes: s.axes, placement: marks(s.partial), ..o.ty.clone() }).collect())
    }
}

impl Way {
    fn sort(&mut self) {
        self.keep.sort();
        self.keep.dedup();
        self.pass.sort_unstable();
        self.pass.dedup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::SystemFile;
    use test_case::test_case;

    fn digit() -> Digit {
        Digit { level: Name::new("chip").unwrap(), part: None }
    }

    /// What is said about the line `ar1` or `ag1` of a program for 2 chips.
    fn asked(program: &str) -> (Made, Needed) {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  memory dram of chip  dram size=1GiB\n  memory near of chip  scratchpad size=1MiB  from dram bw=32\n\nop warp x{{*, a, b}} → {{*, a}} keep a, sum b\n\nprogram\n{program}");
        let f = SystemFile::parse("x", &text).unwrap();
        let report = f.verify().unwrap();
        assert_eq!(report.violations, []);
        let levels = f.levels(0).unwrap();
        let lines = Lines::new(&f.sections[0].program.instrs, &f.sections[0].returns, &levels);
        let k = lines.all.iter().position(|l| matches!(l.placed.instr.op.kind(), Kind::Collective(_))).unwrap();
        let i = &lines.all[k].placed.instr;
        let x = lines.read_by(k, &i.op.operands()[0].value).unwrap();
        (lines.back(x, &digit()), lines.on(lines.made_by(k), undone(&i.out.ty, lines.ty(x), &digit()), &digit()))
    }

    const PIECES: &str = "  chip:ld1: load x ← ext → x : {tok:8/chip, h:4} f64\n  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → g : {tok:8, h:4} f64 ^  after(chip:ld1)\n  chip:ld2: load w ← ext → w : {tok:8, h:4} f64 ^\n";

    /// Who needs all of `tok`, where the reader is line 3.
    #[test_case("softmax g[tok, h] over=tok → y : {tok:8, h:4} f64 ^", "" => vec!["Whole(3, Name(\"tok\"))"]; "the definition says whole")]
    #[test_case("softmax g[tok, h] over=h → y : {tok:8, h:4} f64 ^", "" => vec!["Returned(y)"]; "kept until the end")]
    #[test_case("add g[tok, h], w[tok, h] → y : {tok:8, h:4} f64 ^", ", chip:ld2" => vec!["Returned(y)"]; "what every device has can be cut too")]
    #[test_case("warp g[tok, h] a=h b=tok → y : {h:4} f64 ^", "" => vec!["Sums(3, Name(\"tok\"))"]; "an instruction of the file sums")]
    #[test_case("silu g[tok/chip, h] → y : {tok:8/chip, h:4} f64", "" => vec!["OwnPiece(3)"]; "only the piece that it had")]
    #[test_case("silu g[tok, h/chip] → y : {tok:8, h:4/chip} f64", "" => vec!["Refused(3)"]; "pieces of another axis")]
    #[test_case("unflatten g[tok, h] tok→a:2,b:4 → y : {a:2, b:4, h:4} f64 ^", "" => vec!["Returned(y)"]; "an axis taken apart")]
    #[test_case("unflatten g[tok, h] tok→a:1,b:8 → y : {a:1, b:8, h:4} f64 ^", "" => vec!["Returned(y)"]; "the digit goes to the axis that has cells")]
    fn who_needs_all_of_an_axis(line: &str, after: &str) -> Vec<String> {
        let (_, needed) = asked(&format!("{PIECES}  chip:e1: {line}  after(nvswitch:ag1{after})\n  return y\n"));
        needed.ends.iter().map(short).collect()
    }

    fn short(e: &End) -> String {
        match e {
            End::OwnPiece(k, ..) => format!("OwnPiece({k})"),
            End::OtherPiece(k, piece, _) => format!("OtherPiece({k}, {piece})"),
            End::BeginsWith(k, c, v) => format!("Carries({k}, {c}, begins with {v})"),
            End::GoesOnWith(k, c, v) => format!("Carries({k}, {c}, yields {v})"),
            End::Joins(k, a) => format!("Joins({k}, {a})"),
            End::Refused(k, ..) => format!("Refused({k})"),
            End::Returned(v) => format!("Returned({v})"),
            End::Unread(v) => format!("Unread({v})"),
            e => format!("{e:?}"),
        }
    }

    /// Who needs all of `tok` in the rounds of a loop, which is line 3.
    #[test_case("chip:lp1: loop i:2 → y : {tok:8, h:4} f64 ^", ", chip:ld2", &["chip:e1: add g[tok/i, h], w[tok/i, h] → p : {tok:8/i, h:4} f64 ^chip"], "p" => vec!["Returned(y)"]; "both can be read in pieces of pieces")]
    #[test_case("chip:lp1: loop i:2 → y : {tok:8/chip, h:4} f64", "", &["chip:e1: silu g[tok/(chip·i), h] → p : {tok:8/(chip·i), h:4} f64"], "p" => vec!["OwnPiece(4)"]; "a piece of the piece that it had")]
    #[test_case("chip:lp1: loop i:2 → y : {h:4} f64 +chip", "", &["chip:e1: warp g[tok/(i·chip), h] a=h b=tok → p : {h:4} f64 +chip +i"], "p" => vec!["OtherPiece(4, tok/(i·chip))", "Returned(g)"]; "a piece of the piece of a round")]
    #[test_case("chip:lp1: loop i:2 → y : {h:4} f64 ^", "", &["chip:e1: warp g[tok/i, h] a=h b=tok → p : {h:4} f64 +i"], "p" => vec!["Sums(4, Name(\"tok\"))"]; "a sum over the rounds")]
    #[test_case("chip:lp1: loop i:2 → y : {tok:8▹10, h:4} f64 ^", "", &["chip:pd1: pad g axis=tok 8→10 → p : {tok:8▹10/i, h:4} f64 ^chip"], "p" => vec!["Whole(4, Name(\"tok\"))"]; "padding in rounds")]
    #[test_case("chip:lp1: loop i:2 → y : {tok:8, h:4▹6} f64 ^", "", &["chip:pd1: pad g axis=h 4→6 → p : {tok:8, h:4▹6/i} f64 ^chip", "chip:e1: silu p[tok, h/i] → q : {tok:8, h:4▹6/i} f64 ^chip  after(chip:pd1)"], "q" => vec!["Returned(y)"]; "padding of another axis in rounds")]
    #[test_case("chip:lp1: loop l:2 carry s=g → y : {tok:8, h:4} f64 ^", "", &["chip:e1: silu s[tok, h] → p : {tok:8, h:4} f64 ^"], "p" => vec!["Returned(y)"]; "carried from the first round to the last")]
    #[test_case("chip:lp1: loop l:2 carry s=g → y : {tok:8, h:4} f64 ^", ", chip:ld2", &["chip:e1: silu w[tok, h] → p : {tok:8, h:4} f64 ^"], "p" => vec!["Carries(3, s, yields p)"]; "what comes back is whole")]
    #[test_case("chip:lp1: loop l:2 carry s=w → y : {tok:8, h:4} f64 ^", ", chip:ld2", &["chip:e1: add s[tok, h], g[tok, h] → p : {tok:8, h:4} f64 ^"], "p" => vec!["Carries(3, s, begins with w)", "Returned(y)"]; "what it begins with is whole")]
    fn who_needs_all_of_an_axis_in_rounds(head: &str, after: &str, body: &[&str], yields: &str) -> Vec<String> {
        let body: String = body.iter().map(|l| format!("    {l}\n")).collect();
        // a partial sum cannot be returned (RT4)
        let returns = if head.ends_with("+chip") { "g" } else { "y" };
        let (_, needed) = asked(&format!("{PIECES}  {head}  after(nvswitch:ag1{after})\n{body}    yield {yields}\n  return {returns}\n"));
        needed.ends.iter().map(short).collect()
    }

    /// Two loops have the same names in them. The first one gathers in every round, which the loop could not do afterwards.
    #[test]
    fn a_line_in_a_loop() {
        let body = |cut: &str| format!("    chip:e1: silu x[{cut}, h] → p : {{tok:8/{}, h:4}} f64\n    nvswitch:ag1: all_gather p group=chip axis=tok order=[0 1] → q : {{tok:8/i, h:4}} f64 ^chip  after(chip:e1)\n    yield q\n", &cut[4..]);
        let (made, needed) = asked(&format!("  chip:ld1: load x ← ext → x : {{tok:8, h:4}} f64 ^\n  chip:lp1: loop i:2 → y : {{tok:8, h:4}} f64 ^  after(chip:ld1)\n{0}  chip:lp2: loop i:2 → z : {{tok:8, h:4}} f64 ^  after(chip:lp1)\n{1}  return z\n", body("tok/(i·chip)"), body("tok/(i·chip)").replace("silu x", "silu y")));
        let tok = Name::new("tok").unwrap();
        assert_eq!(made.starts, [(2, Start::Cuts(tok.clone(), "x".parse().unwrap()))]);
        assert_eq!(made.way.keep, [(2, tok.clone(), tok)]);
        assert_eq!(needed.ends.iter().map(short).collect::<Vec<_>>(), ["Joins(1, tok)"]);
    }

    /// What the round before yielded, and what the first one begins with.
    #[test]
    fn back_through_the_rounds() {
        let (made, _) = asked("  chip:ld1: load x ← ext → x : {tok:8/chip, h:4} f64\n  chip:lp1: loop l:3 carry s=x → y : {tok:8/chip, h:4} f64  after(chip:ld1)\n    chip:e1: silu s[tok/chip, h] → p : {tok:8/chip, h:4} f64\n    yield p\n  nvswitch:ag1: all_gather y group=chip axis=tok order=[0 1] → g : {tok:8, h:4} f64 ^  after(chip:lp1)\n  return g\n");
        let tok = Name::new("tok").unwrap();
        assert_eq!((made.starts, made.way), (vec![(0, Start::Loads(tok.clone()))], Way { keep: vec![(2, tok.clone(), tok)], pass: vec![1] }));
    }

    const PART: &str = "  chip:ld1: load x ← ext → x : {h:4/chip} f64\n  chip:ld2: load W ← ext → W : {h:4, o:4} f64 ^\n  chip:m1: matmul x[h/chip], W[h/chip, o] contract=h → y.p : {o:4} f64 +chip  after(chip:ld1, chip:ld2)\n";

    #[test]
    fn a_sum_and_where_its_axis_was_split() {
        let h = Name::new("h").unwrap();
        let (made, needed) = asked(&format!("{PART}  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {{o:4}} f64 ^  after(chip:m1)\n  return x\n"));
        assert_eq!(made.sums, [(2, h.clone())]);
        // W is whole on every chip, and only this line reads pieces of it
        assert_eq!(made.starts, [(0, Start::Loads(h.clone())), (2, Start::Cuts(h, "W".parse().unwrap()))]);
        assert_eq!(needed.ends.iter().map(short).collect::<Vec<_>>(), ["Unread(y)"]);
    }

    /// A product is linear, so the reduction could come after it.
    #[test_case("mul y[o], v[o] → z : {o:4} f64 ^" => vec!["Unread(z)"]; "a product")]
    #[test_case("add y[o], v[o] → z : {o:4} f64 ^" => vec!["Complete(5)"]; "a sum with a value that is no partial sum")]
    #[test_case("copy y[o] → z : {o:4} f64 ^ in near" => vec!["Unread(z)"]; "a copy")]
    fn who_needs_the_sum(line: &str) -> Vec<String> {
        let (_, needed) = asked(&format!("{PART}  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {{o:4}} f64 ^  after(chip:m1)\n  chip:ld3: load v ← ext → v : {{o:4}} f64 ^\n  chip:e1: {line}  after(nvswitch:ar1, chip:ld3)\n  return x\n"));
        needed.ends.iter().map(short).collect()
    }

    /// The type before, although another digit has come or gone in the meantime.
    #[test_case("{a:8} f64 +node", "{a:8} f64 +node +chip" => "{a:8} f64 +node +chip"; "a sum over another level stays")]
    #[test_case("{a:8/node} f64", "{a:8/(pod·node·chip)} f64" => "{a:8/(node·chip)} f64"; "in the order of the axis")]
    #[test_case("{a:8/chip} f64", "{a:8} f64 +chip" => "{a:8} f64 +chip"; "a sum of which each device keeps a piece")]
    fn a_type_as_it_was(after: &str, before: &str) -> String {
        let t = undone(&after.parse().unwrap(), &before.parse().unwrap(), &digit());
        t.to_string()
    }
}
