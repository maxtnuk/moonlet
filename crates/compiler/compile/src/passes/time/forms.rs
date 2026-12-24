//! The rules are those of the instructions, asked with a digit of its own for the pieces.

use super::names::Names;
use moonlet::ops::Kind;
use moonlet::types::OperandAxis;
use moonlet::verify::{Expected, Levels, State};
use moonlet::{Attr, Axis, BinaryName, Coord, Digit, Mark, MarkKind, Name, Op, Placed, Placement, Size, System, Type, ValueName};
use moonlet_logical::{Pos, Problem};
use std::collections::HashMap;

/// Of this many operands, every choice is tried. Of more, only all together and each one alone.
const FEW: usize = 6;

/// `1 entry`, or `5 entries`.
fn entries(n: usize) -> String {
    format!("{n} {}", if n == 1 { "entry" } else { "entries" })
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(super) enum NoPieces {
    #[error("the size of {axis} is not known")]
    Unknown { axis: Name },
    #[error("{axis} has {} on a device, so there are no {pieces} pieces of {}", entries(*of), if *of == 1 { "it" } else { "them" })]
    Few { axis: Name, of: usize, pieces: usize },
    #[error("the size of {axis} is known only when the program starts, so its pieces cannot be written one by one")]
    Late { axis: Name },
    #[error("the devices pad {axis}, so its pieces cannot be written one by one")]
    Padded { axis: Name },
    #[error("a device has {of} of the entries of {axis}, padding included, and rounds of equal size cannot be {pieces} pieces of them")]
    Uneven { axis: Name, of: usize, pieces: usize },
    #[error("all rounds have the same size, so {pieces} rounds of {of} entries of {axis} would leave the last one empty")]
    Idle { axis: Name, of: usize, pieces: usize },
}

impl NoPieces {
    fn help(&self) -> &'static str {
        match self {
            NoPieces::Unknown { .. } => "write the size in the model",
            NoPieces::Late { .. } | NoPieces::Padded { .. } => "compile with --loops, where the pieces are the rounds of a loop, or write a size that the devices divide evenly",
            NoPieces::Few { .. } | NoPieces::Uneven { .. } | NoPieces::Idle { .. } => "use another number of pieces",
        }
    }
}

pub(super) struct Time<'a> {
    axis: Name,
    pub(super) pieces: usize,
    pub(super) loops: bool,
    /// See [`InTurn::ahead`](crate::placement::InTurn::ahead). [`Time::new`] leaves it at 0.
    pub(super) ahead: usize,
    /// The digit of the pieces, and the name of the loops.
    pub(super) round: Name,
    levels: &'a Levels,
    pub(super) leaf: BinaryName,
    every: Vec<Digit>,
}

impl<'a> Time<'a> {
    pub(super) fn new(s: &System, levels: &'a Levels, axis: &str, pieces: usize, loops: bool, names: &mut Names) -> Result<Time<'a>, Problem> {
        let axis = Name::new(axis).ok_or_else(|| Problem::error(Pos::NONE, format!("{axis} is not a name")))?;
        let lines = s.program.every();
        let types: Vec<&Type> = lines.iter().flat_map(|p| p.instr.outs()).map(|o| &o.ty).collect();
        let mut every: Vec<Digit> = vec![];
        for t in &types {
            let marks = if let Placement::Marks(all) = &t.placement { &all[..] } else { &[] };
            let digits = t.axes.iter().flat_map(|a| &a.split).chain(marks.iter().map(|m| &m.digit)).chain(t.owner.iter().map(|c| &c.digit));
            for d in digits {
                if levels.level(&d.level).is_some() && !every.contains(d) {
                    every.push(d.clone());
                }
            }
        }
        let time = Time { axis, pieces, loops, ahead: 0, round: names.round(), levels, leaf: levels.leaf.clone(), every };
        for a in types.iter().flat_map(|t| &t.axes).filter(|a| a.name == time.axis) {
            time.needed_size(a, &a.split).map_err(|e| Problem::error(Pos::NONE, e.to_string()).help(e.help()))?;
        }
        Ok(time)
    }

    pub(super) fn parts(&self, split: &[Digit]) -> Option<usize> {
        split.iter().try_fold(1usize, |n, d| n.checked_mul(self.levels.count(d)?))
    }

    /// (first cell, how many). `7` cells in 3 pieces: 3, 2 and 2.
    pub(super) fn piece(&self, cells: usize, k: usize) -> (usize, usize) {
        let (each, more) = (cells / self.pieces, cells % self.pieces);
        (k * each + k.min(more), each + usize::from(k < more))
    }

    /// So that a device can take one piece after the other of what `split` leaves it. Only rounds need padding.
    fn needed_size(&self, a: &Axis, split: &[Digit]) -> Result<Size, NoPieces> {
        let (axis, pieces) = (a.name.clone(), self.pieces);
        let Some(parts) = self.parts(split).filter(|n| *n > 0) else { return Err(NoPieces::Unknown { axis }) };
        let few = |n: usize| if n / parts < pieces { Err(NoPieces::Few { axis: axis.clone(), of: n / parts, pieces }) } else { Ok(()) };
        // without the last round there must be too little room
        let filled = |actual: usize, to: usize| (pieces - 1) * (to / parts / pieces) * parts < actual;
        match a.size {
            Size::Unknown => Err(NoPieces::Unknown { axis }),
            Size::Exact(n) if !self.loops => few(n).map(|()| a.size),
            Size::UpTo(_) | Size::PaddedUpTo { .. } if !self.loops => Err(NoPieces::Late { axis }),
            Size::Padded { .. } if !self.loops => Err(NoPieces::Padded { axis }),
            Size::Exact(n) => {
                few(n)?;
                let to = n.next_multiple_of(parts * pieces);
                match () {
                    () if to == n => Ok(a.size),
                    () if parts > 1 => Err(NoPieces::Uneven { axis, of: n / parts, pieces }),
                    () if !filled(n, to) => Err(NoPieces::Idle { axis, of: n, pieces }),
                    () => Ok(Size::Padded { actual: n, to }),
                }
            }
            Size::Padded { actual, to } if to % (parts * pieces) == 0 && filled(actual, to) => Ok(a.size),
            Size::Padded { to, .. } => Err(NoPieces::Uneven { axis, of: to / parts, pieces }),
            Size::UpTo(max) if parts == 1 => Ok(Size::PaddedUpTo { max, parts: pieces }),
            Size::PaddedUpTo { parts: of, .. } if of % (parts * pieces) == 0 => Ok(a.size),
            Size::UpTo(max) | Size::PaddedUpTo { max, .. } => Err(NoPieces::Uneven { axis, of: max / parts, pieces }),
        }
    }

    fn digit(&self) -> Digit {
        Digit { level: self.round.clone(), part: None }
    }

    pub(super) fn cut_axis<'t>(&self, t: &'t Type) -> Option<&'t Axis> {
        t.axes.iter().find(|a| a.split.iter().any(|d| d.level == self.round))
    }

    /// In one round. `made` is what follows from the rules, and `whole` what the line makes now.
    fn result(&self, made: State, whole: &Type) -> Option<Type> {
        let mine = |d: &Digit| d.level == self.round;
        let (mut left, old) = (made.clone(), State::of(whole));
        let mut found = usize::from(left.partial.iter().any(mine));
        for a in &mut left.axes {
            found += usize::from(a.split.last().is_some_and(mine));
            a.split.pop_if(|d| mine(d));
        }
        left.partial.retain(|d| !mine(d));
        let same = |a: &Axis, b: &Axis| a.name == b.name && a.split == b.split && a.size.actual() == b.size.actual() && a.size.bound() == b.size.bound();
        let axes = left.axes.len() == old.axes.len() && left.axes.iter().zip(&old.axes).all(|(a, b)| same(a, b));
        let partial = left.partial.len() == old.partial.len() && left.partial.iter().all(|d| old.partial.contains(d));
        let elem = &whole.elem;
        let along = made.axes.iter().any(|a| Some(&a.name) == elem.along.as_ref() && a.split.iter().any(mine));
        if found != 1 || !axes || !partial || along || elem.dtype.has_single_scale() {
            return None;
        }
        let mut marks = match &whole.placement {
            Placement::Full => self.every.iter().map(|d| Mark { kind: MarkKind::Replicated, digit: d.clone() }).collect(),
            Placement::Marks(all) => all.clone(),
        };
        if made.partial.iter().any(mine) {
            marks.push(Mark { kind: MarkKind::Partial, digit: self.digit() });
        }
        Some(Type { axes: made.axes, placement: Placement::Marks(marks), ..whole.clone() })
    }
}

#[derive(Clone, Default)]
pub(super) struct Given(pub(super) HashMap<ValueName, Type>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Read {
    /// For every piece.
    Whole,
    /// That another line has made.
    Piece,
    /// Of a value that is there as one.
    Cut(Cut),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Cut {
    pub(super) axis: Name,
    /// Where the axis is read.
    pub(super) parts: usize,
    /// With the padding that rounds need.
    pub(super) size: Size,
}

pub(super) struct Pieced {
    /// With the digit of the pieces in the brackets of the operands.
    pub(super) op: Op,
    pub(super) reads: Vec<Read>,
    /// Split or partial over the digit of the pieces.
    pub(super) outs: Vec<Type>,
    /// Communications that a piece goes through before this line.
    pub(super) hops: usize,
}

pub(super) struct Form {
    /// How often pieces have to be put together before this line.
    pub(super) level: usize,
    /// `None`: it is done once.
    pub(super) pieced: Option<Pieced>,
}

struct Seen {
    /// The level from which on all of it is there.
    whole: usize,
    piece: Option<Piece>,
}

struct Piece {
    ty: Type,
    level: usize,
    /// Those of its line, and this one if it is a communication.
    hops: usize,
}

/// One for each line.
pub(super) struct Forms {
    pub(super) all: Vec<Form>,
    /// Also of the values around the lines. As wholes.
    pub(super) types: HashMap<ValueName, Type>,
}

impl Forms {
    /// A line comes after those that make what it reads, as in every plan.
    pub(super) fn of(time: &Time, lines: &[Placed], around: &Given) -> Forms {
        let mut forms = Forms { all: vec![], types: around.0.clone() };
        let mut seen: HashMap<&ValueName, Seen> = HashMap::new();
        for p in lines {
            let form = forms.pieced(time, p, &seen).unwrap_or_else(|| {
                let level = p.instr.reads().into_iter().filter_map(|v| seen.get(v)).map(|s| s.whole).max().unwrap_or(0);
                Form { level, pieced: None }
            });
            for (k, o) in p.instr.outs().enumerate() {
                let after = |x: &Pieced| x.hops + usize::from(p.binary != time.leaf);
                let piece = form.pieced.as_ref().filter(|x| time.cut_axis(&x.outs[k]).is_some()).map(|x| Piece { ty: x.outs[k].clone(), level: form.level, hops: after(x) });
                seen.insert(&o.name, Seen { whole: form.level + usize::from(form.pieced.is_some()), piece });
                forms.types.insert(o.name.clone(), o.ty.clone());
            }
            forms.all.push(form);
        }
        forms
    }

    pub(super) fn pieces(&self) -> usize {
        self.all.iter().filter(|f| f.pieced.is_some()).count()
    }

    /// Level → the first line that is done in pieces.
    pub(super) fn first(&self) -> HashMap<usize, usize> {
        let mut first = HashMap::new();
        for (k, f) in self.all.iter().enumerate().filter(|(_, f)| f.pieced.is_some()) {
            first.entry(f.level).or_insert(k);
        }
        first
    }

    /// With as many operands in pieces as its rules allow.
    fn pieced(&self, time: &Time, p: &Placed, seen: &HashMap<&ValueName, Seen>) -> Option<Form> {
        let op = &p.instr.op;
        match op.kind() {
            Kind::Compute | Kind::Collective(_) => {}
            // the same devices do every round of a loop
            Kind::Send { .. } if !time.loops => {}
            _ => return None,
        }
        let made: Vec<&Type> = op.inputs().into_iter().map(|v| self.types.get(v)).collect::<Option<_>>()?;
        let can: Vec<Option<(Read, Type)>> = (0..made.len()).map(|k| self.choice(time, op, k, made[k], seen)).collect();
        let those: Vec<usize> = (0..can.len()).filter(|k| can[*k].is_some()).collect();
        let sets: Vec<Vec<usize>> = if those.len() <= FEW {
            let mut all: Vec<Vec<usize>> = (1..1usize << those.len()).map(|m| those.iter().enumerate().filter(|(b, _)| m >> b & 1 == 1).map(|(_, k)| *k).collect()).collect();
            // most first; then those that have the axis under its own name, and then the first operands
            let own = |s: &Vec<usize>| s.iter().filter(|k| made[**k].axes.iter().any(|a| a.name == time.axis)).count();
            all.sort_by(|a, b| b.len().cmp(&a.len()).then(own(b).cmp(&own(a))).then(a.cmp(b)));
            all
        } else {
            std::iter::once(those.clone()).chain(those.iter().map(|k| vec![*k])).collect()
        };
        sets.into_iter().find_map(|set| {
            let mut reads: Vec<Option<(Read, Type)>> = (0..made.len()).map(|k| can[k].clone().filter(|_| set.contains(&k))).collect();
            let axes: Vec<Name> = reads.iter().flatten().filter_map(|(r, t)| if let Read::Cut(c) = r { Some(c.axis.clone()) } else { time.cut_axis(t).map(|a| a.name.clone()) }).collect();
            for (k, r) in reads.iter_mut().enumerate().filter(|(_, r)| r.is_none()) {
                // what is read together with a piece is cut like it
                *r = axes.iter().find_map(|a| cut(time, op, k, made[k], a));
            }
            self.together(time, p, &made, reads, seen)
        })
    }

    fn choice(&self, time: &Time, op: &Op, k: usize, made: &Type, seen: &HashMap<&ValueName, Seen>) -> Option<(Read, Type)> {
        if let Some(piece) = seen.get(op.inputs()[k]).and_then(|s| s.piece.as_ref()) {
            // devices that cut further where they read would take other cells of a piece than of the whole
            let as_made = op.written_axes().get(k).is_none_or(|x| x.axes.iter().zip(&made.axes).all(|(r, a)| r.split == a.split || time.cut_axis(&piece.ty).is_none_or(|c| c.name != r.name)));
            if as_made {
                return Some((Read::Piece, piece.ty.clone()));
            }
        }
        cut(time, op, k, made, &time.axis)
    }

    fn together(&self, time: &Time, p: &Placed, made: &[&Type], reads: Vec<Option<(Read, Type)>>, seen: &HashMap<&ValueName, Seen>) -> Option<Form> {
        let whole = |k: usize| seen.get(p.instr.op.inputs()[k]).map_or(0, |s| s.whole);
        let piece = |k: usize| seen.get(p.instr.op.inputs()[k]).and_then(|s| s.piece.as_ref());
        let near = |x: &Piece| !time.loops || same_owner(&x.ty.owner, &p.instr.out.ty.owner);
        let levels = reads.iter().enumerate().map(|(k, r)| match (r, piece(k)) {
            (Some((Read::Piece, _)), Some(x)) if near(x) => x.level,
            _ => whole(k),
        });
        let level = levels.max().unwrap_or(0);
        let mut op = p.instr.op.clone();
        let (mut types, mut how, mut hops) = (vec![], vec![], 0);
        for (k, r) in reads.into_iter().enumerate() {
            let Some((mut read, ty)) = r else {
                types.push(made[k].clone());
                how.push(Read::Whole);
                continue;
            };
            let name = if let Read::Cut(c) = &read { c.axis.clone() } else { time.cut_axis(&ty)?.name.clone() };
            if !op.written_axes().is_empty() {
                let x: &mut OperandAxis = op.operands_mut()[k].axes.iter_mut().find(|a| a.name == name)?;
                x.split.push(time.digit());
            }
            if let (Read::Piece, Some(x)) = (&read, piece(k)) {
                if !time.loops {
                    hops = hops.max(if x.level == level { x.hops } else { 0 });
                } else if x.level != level || !near(x) {
                    // the loop that made it is over, so this one cuts what it gave
                    if op.written_axes().is_empty() {
                        return None;
                    }
                    let a = time.cut_axis(&ty)?;
                    let split: Vec<Digit> = a.split.iter().filter(|d| d.level != time.round).cloned().collect();
                    read = Read::Cut(Cut { axis: name, parts: time.parts(&split)?, size: a.size });
                }
            }
            types.push(ty);
            how.push(read);
        }
        let t = op.infer_result(&types.iter().collect::<Vec<_>>());
        if !t.broken.is_empty() {
            return None;
        }
        let first = self.state(time, t.expected?, &p.instr.out.ty)?;
        let outs: Vec<Type> = std::iter::once(first).chain(t.more).zip(p.instr.outs()).map(|(s, o)| time.result(s, &o.ty)).collect::<Option<_>>()?;
        // what names an axis and keeps it, such as rmsnorm_apply, can need the size of all of it, which a piece written by itself does not have
        let named = |a: &Attr| matches!(a, Attr::Axis(n) if outs.iter().any(|t| time.cut_axis(t).is_some_and(|c| c.name == *n)));
        if !time.loops && op.attrs().iter().any(named) {
            return None;
        }
        (outs.len() == 1 + p.instr.more.len()).then_some(Form { level, pieced: Some(Pieced { op, reads: how, outs, hops }) })
    }

    /// Where the rules leave something to the line, it decides as it does now.
    fn state(&self, time: &Time, e: Expected, now: &Type) -> Option<State> {
        let cut = |a: &Axis| a.split.iter().any(|d| d.level == time.round);
        match e {
            Expected::Exact(s) => Some(s),
            Expected::Stage { mid, last } => {
                let partial = |s: &State| s.partial.iter().filter(|d| d.level != time.round).count();
                let old = State::of(now).partial.len();
                [mid, last].into_iter().find(|s| partial(s) == old)
            }
            Expected::Pad { mut state, may_split } => {
                for a in state.axes.iter_mut().filter(|a| may_split.contains(&a.name)) {
                    if cut(a) {
                        return None;
                    }
                    a.split = now.axes.iter().find(|o| o.name == a.name)?.split.clone();
                }
                Some(state)
            }
            Expected::Regrouped { state, read, made } => {
                // of uneven pieces, those of the single axis would not be those of the several ones
                let even = |a: &Axis| {
                    let devices: Vec<Digit> = a.split.iter().filter(|d| d.level != time.round).cloned().collect();
                    !cut(a) || a.size.cells().zip(time.parts(&devices)).is_some_and(|(n, d)| n.is_multiple_of(d * time.pieces))
                };
                let count = |d: &Digit| if d.level == time.round { Some(time.pieces) } else { time.levels.count(d) };
                let before = read.iter().all(even);
                state.regrouped(&read, &made, &count).ok().filter(|s| before && s.axes.iter().all(even))
            }
            Expected::Load | Expected::Stated { .. } | Expected::Outside(_) => None,
        }
    }
}

/// `None` if it is written without axes, or there are no pieces.
fn cut(time: &Time, op: &Op, k: usize, made: &Type, axis: &Name) -> Option<(Read, Type)> {
    let split = &op.written_axes().get(k)?.axes.iter().find(|a| a.name == *axis)?.split;
    let at = made.axes.iter().position(|a| a.name == *axis)?;
    let size = time.needed_size(&made.axes[at], split).ok()?;
    if made.elem.along.as_ref() == Some(axis) {
        return None;
    }
    let mut ty = made.clone();
    ty.axes[at].size = size;
    if made.axes[at].split == *split && !split.is_empty() {
        ty.axes[at].split.push(time.digit());
    }
    Some((Read::Cut(Cut { axis: axis.clone(), parts: time.parts(split)?, size }), ty))
}

pub(super) fn same_owner(a: &[Coord], b: &[Coord]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.contains(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const TOP: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n";

    /// What becomes of each line for three pieces of `t`: the operands (w: whole, p: piece, c: cut), the level and the communications before it.
    fn forms(lines: &str, last: &str, loops: bool) -> String {
        let s = System::parse("x", &format!("{TOP}{lines}  return {last}\n")).unwrap_or_else(|e| panic!("{e}"));
        let levels = s.levels().unwrap();
        let time = Time::new(&s, &levels, "t", 3, loops, &mut Names::of(&s)).unwrap();
        let all = Forms::of(&time, &s.program.instrs, &Given::default()).all;
        let read = |r: &Read| match r {
            Read::Whole => "w",
            Read::Piece => "p",
            Read::Cut(_) => "c",
        };
        let one = |f: &Form| f.pieced.as_ref().map_or(format!("-{}", f.level), |x| format!("{}{}+{}", x.reads.iter().map(read).collect::<String>(), f.level, x.hops));
        all.iter().map(one).collect::<Vec<_>>().join(" ")
    }

    const X: &str = "  chip:ld1: load x ← ext → x : {t:6, h:4} f32 ^\n";

    #[test_case("  chip:e1: silu x[t, h] → y : {t:6, h:4} f32 ^  after(chip:ld1)\n  chip:e2: mul y[t, h], x[t, h] → z : {t:6, h:4} f32 ^  after(chip:ld1, chip:e1)\n", "-0 c0+0 pc0+0"; "nothing mixes")]
    #[test_case("  chip:e1: softmax x[t, h] over=t → y : {t:6, h:4} f32 ^  after(chip:ld1)\n  chip:e2: silu y[t, h] → z : {t:6, h:4} f32 ^  after(chip:e1)\n", "-0 -0 c0+0"; "over the axis")]
    #[test_case("  chip:e1: sum x[t, h] over=t → s : {h:4} f32 ^  after(chip:ld1)\n  chip:e2: mul x[t, h], s[h] → z : {t:6, h:4} f32 ^  after(chip:ld1, chip:e1)\n", "-0 c0+0 cw1+0"; "a sum is whole after all pieces")]
    #[test_case("  chip:e1: silu x[t, h] → y : {t:6, h:4} f32 ^  after(chip:ld1)\n  chip:e2: rename y[t, h] t→u → k : {u:6, h:4} f32 ^  after(chip:e1)\n  chip:m1: matmul y[t, h], k[u, h] contract=h → z : {t:6, u:6} f32 ^  after(chip:e1, chip:e2)\n", "-0 c0+0 p0+0 pw1+0"; "every entry with every other one")]
    fn lines(text: &str, want: &str) {
        for loops in [false, true] {
            let want = if loops { want.replace("pw1", "cw1") } else { want.to_string() };
            assert_eq!(forms(&format!("{X}{text}"), "z", loops), want);
        }
    }

    /// Pieces of 3, 2 and 2 entries of `t` would be 6, 4 and 4 of `a`, but 14 entries are cut into 5, 5 and 4. What counts is what a device has.
    #[test_case(6, "", "-0 c0+0 p0+0"; "even")]
    #[test_case(7, "", "-0 -0 -0"; "uneven")]
    #[test_case(12, "/chip", "-0 c0+0 p0+0"; "even on every device")]
    #[test_case(8, "/chip", "-0 -0 -0"; "uneven on every device")]
    fn axes_put_together(n: usize, chip: &str, want: &str) {
        let tail = if chip.is_empty() { " ^" } else { "" };
        let a = 2 * n;
        let lines = format!("  chip:ld1: load x ← ext → x : {{t:{n}{chip}, h:2}} f32{tail}\n  chip:e1: flatten x[t{chip}, h] t,h→a → y : {{a:{a}{chip}}} f32{tail}  after(chip:ld1)\n  chip:e2: silu y[a{chip}] → z : {{a:{a}{chip}}} f32{tail}  after(chip:e1)\n");
        assert_eq!(forms(&lines, "z", false), want);
    }

    /// 3 pieces on 2 chips. Rounds have equal sizes, so there the axis gets padding if no device divides it.
    #[test_case("t:6", true => "t:6"; "even")]
    #[test_case("t:7", true => "t:7▹9"; "3 entries, 3, and 1 with 2 of padding")]
    #[test_case("t:7", false => "t:7"; "pieces of other sizes")]
    #[test_case("t:4", true => "Idle"; "2 entries, 2, and none")]
    #[test_case("t:2", true => "Few"; "fewer entries than pieces")]
    #[test_case("t:12/chip", true => "t:12/chip"; "even on every chip")]
    #[test_case("t:8/chip", true => "Uneven"; "4 entries on every chip")]
    #[test_case("t:11▹12/chip", true => "t:11▹12/chip"; "the padding of the devices is enough")]
    #[test_case("t:11▹12/chip", false => "Padded"; "the pieces would have padding")]
    fn sizes_that_can_be_cut(axis: &str, loops: bool) -> String {
        let s = System::parse("x", &format!("{TOP}{X}  return x\n")).unwrap();
        let levels = s.levels().unwrap();
        let time = Time::new(&s, &levels, "t", 3, loops, &mut Names::of(&s)).unwrap();
        let ty: Type = format!("{{{axis}}} f32").parse().unwrap();
        match time.needed_size(&ty.axes[0], &ty.axes[0].split) {
            Ok(size) => Axis { size, ..ty.axes[0].clone() }.to_string(),
            Err(e) => format!("{e:?}").split_once(' ').unwrap().0.to_string(),
        }
    }

    #[test_case(7, &[(0, 3), (3, 2), (5, 2)]; "the first ones have more")]
    #[test_case(6, &[(0, 2), (2, 2), (4, 2)]; "even")]
    fn cells(n: usize, want: &[(usize, usize)]) {
        let s = System::parse("x", &format!("{TOP}{X}  return x\n")).unwrap();
        let levels = s.levels().unwrap();
        let time = Time::new(&s, &levels, "t", 3, false, &mut Names::of(&s)).unwrap();
        assert_eq!((0..3).map(|k| time.piece(n, k)).collect::<Vec<_>>(), want);
    }
}
