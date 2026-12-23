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
//! would do with the value as it was before the communication is asked of [`transfer`], which is what the verifier uses.

use moonlet::ops::{AxisRule, Kind};
use moonlet::verify::{transfer, Expected, Levels, Rule, State};
use moonlet::{Digit, Mark, MarkKind, Name, Operand, OperandAxis, Placed, Placement, Type, ValueName};
use std::collections::{HashMap, HashSet};

/// The lines of one program that has no loops over layers.
pub struct Lines<'a> {
    pub all: Vec<&'a Placed>,
    pub returns: Option<&'a ValueName>,
    pub levels: &'a Levels,
    made: HashMap<&'a ValueName, (usize, &'a Type)>,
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
    /// Communication over other links, and computation with partial sums.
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
    /// A loop. What happens in its rounds is not followed.
    Loop,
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
    /// It reads only the piece that the device had before.
    OwnPiece(usize, Name, ValueName),
    /// It does not work with pieces of the axis, and this is what the verifier would say.
    Refused(usize, Name, String),
    /// A loop. What happens in its rounds is not followed.
    Loop(usize),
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
    pub fn new(all: Vec<&'a Placed>, returns: Option<&'a ValueName>, levels: &'a Levels) -> Lines<'a> {
        let made = all.iter().enumerate().flat_map(|(k, p)| p.instr.outs().map(move |o| (&o.name, (k, &o.ty)))).collect();
        Lines { all, returns, levels, made }
    }

    /// The line that makes a value, and its type.
    pub fn maker(&self, v: &ValueName) -> Option<(usize, &'a Type)> {
        self.made.get(v).copied()
    }

    /// The lines that read a value, also those that have lines inside of them that do.
    pub fn readers(&self, v: &ValueName) -> impl Iterator<Item = usize> {
        self.all.iter().enumerate().filter(move |(_, p)| p.instr.reads().contains(&v)).map(|(k, _)| k)
    }

    /// How the value `x` came to have the digit `d`.
    pub fn back(&self, x: &'a ValueName, d: &Digit) -> Made {
        let mut out = Made::default();
        let (mut open, mut seen) = (vec![x], HashSet::from([x]));
        while let Some(v) = open.pop() {
            let Some((k, ty)) = self.maker(v) else { continue };
            let op = &self.all[k].instr.op;
            let Some(after) = held(ty, d) else { continue };
            let start = |piece: fn(Name) -> Start| if let Held::Piece(a) = &after { piece(a.clone()) } else { Start::Unknown };
            let alone = match op.kind() {
                Kind::Loop { .. } => Some(Start::Loop),
                Kind::Load { .. } => Some(start(Start::Loads)),
                Kind::Move { .. } => Some(start(Start::Makes)),
                Kind::Compute(_) | Kind::Collective(_) | Kind::Send { .. } => None,
            };
            if let Some(s) = alone {
                out.starts.push((k, s));
                continue;
            }
            let mut found = false;
            for (o, whole) in op.operands().iter().filter_map(|o| Some((o, self.maker(&o.value)?.1))) {
                let Some(before) = held(&read(o, whole), d) else { continue };
                found = true;
                match (&before, &after) {
                    (Held::Piece(a), Held::Part) => out.sums.push((k, a.clone())),
                    (Held::Piece(a), Held::Piece(b)) if matches!(op.kind(), Kind::Compute(_)) => out.way.keep.push((k, a.clone(), b.clone())),
                    _ => out.way.pass.push(k),
                }
                match before {
                    Held::Piece(a) if held(whole, d).is_none() => out.starts.push((k, Start::Cuts(a, o.value.clone()))),
                    _ if seen.insert(&o.value) => open.push(&o.value),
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
    pub fn on(&self, y: &'a ValueName, before: Type, d: &Digit) -> Needed {
        let mut out = Needed::default();
        // the values that would be another ones, with the types that they would have
        let mut other: HashMap<&ValueName, Type> = HashMap::from([(y, before)]);
        let mut values = vec![y];
        let from = self.maker(y).map_or(0, |(k, _)| k + 1);
        for (k, p) in self.all.iter().enumerate().skip(from) {
            let i = &p.instr;
            if !i.reads().iter().any(|v| other.contains_key(v)) {
                continue;
            }
            let becomes = match i.op.kind() {
                Kind::Loop { .. } => Err(End::Loop(k)),
                Kind::Compute(_) => self.instead(k, &other, d),
                Kind::Load { .. } | Kind::Collective(_) | Kind::Send { .. } | Kind::Move { .. } => {
                    out.way.pass.push(k);
                    let x = i.op.operands().iter().find_map(|o| other.get(&o.value));
                    Ok(x.map(|x| undone(&i.out.ty, x, d)).into_iter().collect())
                }
            };
            let types = match becomes {
                Ok(types) => types,
                Err(end) => {
                    out.ends.push(end);
                    continue;
                }
            };
            if matches!(i.op.kind(), Kind::Compute(_)) {
                let before = i.op.operands().iter().find_map(|o| held(other.get(&o.value)?, d));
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
            for (o, ty) in i.outs().zip(types).filter(|(_, t)| held(t, d).is_some()) {
                values.push(&o.name);
                other.insert(&o.name, ty);
            }
        }
        for v in values {
            if self.returns == Some(v) {
                out.ends.push(End::Returned(v.clone()));
            } else if self.readers(v).next().is_none() {
                out.ends.push(End::Unread(v.clone()));
            }
        }
        out.way.sort();
        out
    }

    /// The types that the results of line `k` would have if it read these values with other types, or why it cannot.
    fn instead(&self, k: usize, other: &HashMap<&ValueName, Type>, d: &Digit) -> Result<Vec<Type>, End> {
        let i = &self.all[k].instr;
        let now = |o: &Operand| self.maker(&o.value).map(|(_, t)| t);
        let (mut op, mut types, mut at) = (i.op.clone(), vec![], None);
        for o in op.operands_mut() {
            let Some(real) = now(o) else { return Err(End::Unknown(k)) };
            let Some(ty) = other.get(&o.value) else {
                types.push(real);
                continue;
            };
            at = at.or(held(ty, d));
            for (r, a) in o.axes.iter_mut().zip(&ty.axes).filter(|(_, a)| a.split.contains(d)) {
                if r.split == a.split {
                    return Err(End::OwnPiece(k, a.name.clone(), o.value.clone()));
                }
                r.split = a.split.clone();
            }
            types.push(ty);
        }
        let Some(at) = at else { return Err(End::Unknown(k)) };
        let mut t = transfer(&op, &types);
        if let (false, Held::Piece(axis)) = (t.broken.is_empty(), &at) {
            // an operand that every device has whole can be read in the same pieces
            let split = op.operands().iter().flat_map(|o| &o.axes).find(|r| r.name == *axis && r.split.contains(d)).map(|r| r.split.clone());
            let whole = |r: &&mut OperandAxis| r.name == *axis && r.split.is_empty();
            let mut cut = false;
            for r in op.operands_mut().iter_mut().flat_map(|o| &mut o.axes).filter(whole) {
                r.split = split.clone().unwrap_or_default();
                cut = true;
            }
            if cut {
                t = transfer(&op, &types);
            }
        }
        if let Held::Part = at {
            // that it is allowed is undecided (SPEC 6.4)
            if !t.broken.is_empty() || t.open.iter().any(|r| r.rule == Rule::O3) {
                return Err(End::Complete(k));
            }
        } else if let (Held::Piece(axis), Some(r)) = (&at, t.broken.first()) {
            let whole = i.op.def().definition().is_some_and(|def| def.axis_rule(&i.op, axis) == AxisRule::Whole);
            return Err(if whole { End::Whole(k, axis.clone()) } else { End::Refused(k, axis.clone(), r.detail.clone()) });
        }
        let first = match t.expected {
            Some(Expected::Exact(s) | Expected::Pad { state: s, .. }) => s,
            Some(Expected::Regrouped { state, read, made }) => match (state.regrouped(&read, &made, &|d| self.levels.count(d)), at) {
                (Ok(s), _) => s,
                (Err(why), Held::Piece(axis)) => return Err(End::Refused(k, axis, why.to_string())),
                (Err(_), Held::Part) => return Err(End::Unknown(k)),
            },
            Some(Expected::Load | Expected::Stage { .. } | Expected::Outside(_)) | None => return Err(End::Unknown(k)),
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
        let report = moonlet::verify::verify_file(&f).unwrap();
        assert_eq!(report.violations, []);
        let levels = f.levels(0).unwrap();
        let lines = Lines::new(f.sections[0].program.instrs.iter().collect(), f.sections[0].returns.as_ref(), &levels);
        let i = &lines.all.iter().find(|p| matches!(p.instr.op.kind(), Kind::Collective(_))).unwrap().instr;
        let x = &i.op.operands()[0].value;
        let like = lines.maker(x).unwrap().1;
        (lines.back(x, &digit()), lines.on(&i.out.name, undone(&i.out.ty, like, &digit()), &digit()))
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
            End::Refused(k, ..) => format!("Refused({k})"),
            End::Returned(v) => format!("Returned({v})"),
            End::Unread(v) => format!("Unread({v})"),
            e => format!("{e:?}"),
        }
    }

    const PART: &str = "  chip:ld1: load x ← ext → x : {h:4/chip} f64\n  chip:ld2: load W ← ext → W : {h:4, o:4} f64 ^\n  chip:m1: matmul x[h/chip], W[h/chip, o] contract=h → y.p : {o:4} f64 +chip  after(chip:ld1, chip:ld2)\n";

    #[test]
    fn a_sum_and_where_its_axis_was_split() {
        let h = Name::new("h").unwrap();
        let (made, needed) = asked(&format!("{PART}  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {{o:4}} f64 ^  after(chip:m1)\n  return x\n"));
        assert_eq!(made.sums, [(2, h.clone())]);
        // W is whole on every chip, and only this line reads pieces of it
        assert_eq!(made.starts, [(0, Start::Loads(h.clone())), (2, Start::Cuts(h, "W".parse().unwrap()))]);
        assert_eq!(needed.ends.iter().map(short).collect::<Vec<_>>(), ["Unread(y)"]);
    }

    /// That a product with a partial sum is accepted is undecided, so it is not a way on (SPEC 6.4). A copy computes nothing.
    #[test_case("mul y[o], v[o] → z : {o:4} f64 ^" => vec!["Complete(5)"]; "a product")]
    #[test_case("copy y[o] → z : {o:4} f64 ^ in near" => vec!["Unread(z)"]; "a copy")]
    fn who_needs_the_sum(line: &str) -> Vec<String> {
        let (_, needed) = asked(&format!("{PART}  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {{o:4}} f64 ^  after(chip:m1)\n  chip:ld3: load v ← ext → v : {{o:4}} f64 ^\n  chip:e1: {line}  after(nvswitch:ar1, chip:ld3)\n  return x\n"));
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
