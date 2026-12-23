//! What the system says that every device does, in the form in which a run is compared with it.

use crate::compute::number_of;
use crate::linear::Chains;
use crate::made::Tables;
use crate::point::{blind, points, Halves, Point};
use crate::piece::{merged_fixed, Digit, Dim, Fixed, Piece};
use crate::Error;
use moonlet::dtype::Precision;
use moonlet::ops::{Instructions, Kind};
use moonlet::{InstrRef, MarkKind, Placement, System, Type, ValueName};
use moonlet_same::{Expr, Id, Whole};
use moonlet_split::{DeviceProgram, Machine, RunPlan};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Operations of which it is known here what PyTorch calls them. If a system has another one, a run can write it out in a way that
/// is not in the system, and still be right.
///
/// `top_k` is the name that files gave to `topk` before it was a standard instruction.
const UNDERSTOOD: [&str; 33] = ["input", "matmul", "mul", "add", "sub", "div", "scale", "offset", "maximum", "minimum", "clamp_min", "clamp_max", "sqrt", "sum", "amax", "silu", "exp", "log", "cos", "sin", "softmax", "topk", "top_k", "rmsnorm", "rotate_half", "causal_inf", "position", "lookup", "select", "convert", "rename", "flatten", "unflatten"];

/// More ways than these to name the axes of one tensor are not looked at.
const VIEWS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Moves {
    Reduce,
    Gather,
    /// From one device to another.
    Send,
}

impl Moves {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Moves::Reduce => "all_reduce",
            Moves::Gather => "all_gather",
            Moves::Send => "send",
        }
    }
}

/// A line that communicates.
pub(crate) struct Exchange {
    pub(crate) line: InstrRef,
    pub(crate) moves: Moves,
    pub(crate) of: Id,
    pub(crate) reads: ValueName,
    /// By device: who takes part, and the piece that it gives. Nobody, if the device has nothing to do with it; for a `send`, the sender and then
    /// the receiver.
    pub(crate) groups: Vec<Vec<usize>>,
    pub(crate) pieces: Vec<Fixed>,
    /// The line says in which order it adds, and another one could give other digits.
    pub(crate) ordered: bool,
    /// What each device gives.
    pub(crate) cells: usize,
    pub(crate) bytes: usize,
    /// The pieces have cells that a run can leave out.
    pub(crate) padded: bool,
}

/// An expression with the same cells as another one.
struct View {
    of: Id,
    /// Which digits of the other one are which of this.
    table: Vec<(Digit, Digit)>,
    entry: Entry,
}

/// Entry 3 of `tok` is a piece of a value with the axis `tok`, and all of another value, `select … axis=tok index=3`. So are the cells 9 to 12 of 12,
/// `cut … from=9`, and a value that is joined with others, if its cells are an equal part of the axis.
enum Entry {
    None,
    /// Only the piece with this number of the digit is in this view, which does not have the axis.
    Only(Digit, usize),
    /// In this view it is the piece with this number.
    Is(Digit, usize),
}

pub(crate) struct Program {
    pub(crate) whole: Whole,
    pub(crate) devices: usize,
    pub(crate) machine: Machine,
    /// The inputs, by the name that the line loads.
    pub(crate) loads: BTreeMap<String, Vec<(Id, Type)>>,
    /// In the order that all devices follow.
    pub(crate) exchanges: Vec<Exchange>,
    /// In the order of the text.
    pub(crate) returns: Vec<(Id, ValueName, Type)>,
    /// Whether everything that it computes is known by the name that PyTorch has for it, and no line has an infinite number.
    pub(crate) understood: bool,
    /// Whether a line has `by=inf` or `by=-inf`. Such a bound does nothing, and x − ∞ is the same for every x, so two values of the system can be
    /// equal, and a program can write them in ways that are not looked for.
    pub(crate) infinite: bool,
    /// Whether it loads a value without axes, which can be a number that a program writes in its text.
    pub(crate) has_numbers: bool,
    pub(crate) chains: Chains,
    pub(crate) tables: Tables,
    pub(crate) points: Vec<Option<Point>>,
    /// Which of them have none for a reason that leaves everything open.
    pub(crate) blind: Vec<bool>,
    /// Which of them are made with a `cut` or a `join`. Such a value can be written in many ways: joined first and computed later, or the other way
    /// round. So that a tensor is another expression does not say that it has other cells.
    pub(crate) parted: Vec<bool>,
    pub(crate) halves: Halves,
    /// For each device, which pieces of the axes it has.
    pub(crate) own: Vec<Fixed>,
    names: HashMap<Id, Vec<(ValueName, Type)>>,
    /// The lines before each line, also by way of others.
    before: HashMap<InstrRef, HashSet<InstrRef>>,
    /// What an expression is with its axes renamed, taken apart or joined, and back.
    views: HashMap<Id, Vec<View>>,
}

fn unsupported(at: impl ToString, what: impl ToString) -> Error {
    Error::Unsupported { at: at.to_string(), what: what.to_string() }
}

/// Whether some of the cells are only there so that all pieces have the same size.
pub(crate) fn is_padded(t: &Type) -> bool {
    t.axes.iter().any(|a| a.size.is_padded())
}

/// Whether each device has only a part of the sum.
fn is_partial(t: &Type) -> bool {
    matches!(&t.placement, Placement::Marks(m) if m.iter().any(|m| m.kind == MarkKind::Partial))
}

impl Program {
    pub(crate) fn of(system: &System, known: &Instructions) -> Result<Program, Error> {
        let system = system.clone().unroll()?;
        let whole = Whole::of(&system, known)?;
        let files = moonlet_split::split_with(&system.to_string(), known)?;
        let plan = RunPlan::parse(moonlet_split::PLAN, &files[moonlet_split::PLAN])?;
        let programs = plan.devices.iter().map(|l| {
            let name = format!("{}{}", l.program, moonlet_split::PROGRAM);
            DeviceProgram::parse_with(&name, &files[&name], known)
        });
        let programs = programs.collect::<Result<Vec<_>, _>>()?;
        let machine = programs[0].machine.clone();
        let infinite = whole.all().iter().any(|e| number_of(e, "by").is_some_and(f64::is_infinite));
        let mut p = Program {
            devices: programs.len(),
            loads: BTreeMap::new(),
            exchanges: vec![],
            returns: vec![],
            understood: whole.all().iter().all(|e| UNDERSTOOD.contains(&e.op.as_str())) && !infinite,
            infinite,
            has_numbers: false,
            chains: Chains::of(whole.all()),
            tables: Tables::none(),
            points: vec![],
            blind: vec![],
            parted: vec![],
            halves: Halves::new(),
            own: vec![Fixed::new(); programs.len()],
            names: HashMap::new(),
            before: HashMap::new(),
            views: HashMap::new(),
            whole,
            machine,
        };
        for placed in &system.program.instrs {
            let i = &placed.instr;
            let line = InstrRef { section: None, binary: placed.binary.clone(), id: i.id.clone() };
            let mut before: HashSet<InstrRef> = i.after.iter().cloned().collect();
            i.after.iter().filter_map(|a| p.before.get(a)).for_each(|b| before.extend(b.iter().cloned()));
            p.before.insert(line.clone(), before);
            for o in i.outs() {
                if o.ty.axes.iter().any(|a| a.size.actual().is_none()) {
                    return Err(unsupported(&line, format!("{} has an axis whose size is not known", o.ty)));
                }
                o.ty.owner.iter().try_for_each(|c| p.machine.index(0, &c.digit).map(|_| ()))?;
                let id = p.whole.value(&o.name).expect("every value of a system is an expression");
                p.names.entry(id).or_default().push((o.name.clone(), o.ty.clone()));
            }
            let moves = match (i.op.kind(), i.op.mnemonic()) {
                (Kind::Load { source, .. }, _) => {
                    let id = p.whole.value(&i.out.name).expect("a load is an expression");
                    p.has_numbers |= i.out.ty.axes.is_empty();
                    p.loads.entry(source.to_string()).or_default().push((id, i.out.ty.clone()));
                    continue;
                }
                (Kind::Compute, _) | (_, "copy") => continue,
                (Kind::Collective(_), "all_reduce" | "switch_reduce") => Moves::Reduce,
                (Kind::Collective(_), "all_gather") => Moves::Gather,
                (Kind::Send { .. }, _) => Moves::Send,
                _ => return Err(unsupported(&line, i.op.mnemonic())),
            };
            let reads = i.op.operands()[0].value.clone();
            let of = p.whole.value(&reads).expect("it was made");
            let ty = &p.names[&of].iter().find(|(v, _)| *v == reads).expect("a value is made before it is read").1;
            if moves == Moves::Send && is_partial(ty) {
                return Err(unsupported(&line, format!("send of a part of the sum {reads}")));
            }
            // the others have nothing to do, and their programs do not have the line
            let there = |k: usize| p.holds(ty, k) || moves == Moves::Send && p.holds(&i.out.ty, k);
            let group = |(k, d): (usize, &DeviceProgram)| if there(k) { Ok(d.group(i, k)?.unwrap_or_default()) } else { Ok(vec![]) };
            let groups = programs.iter().enumerate().map(group).collect::<Result<Vec<_>, Error>>()?;
            let pieces = (0..p.devices).map(|k| p.fixed(ty, k)).collect::<Result<_, _>>()?;
            let cells: usize = p.machine.local_shape(ty)?.iter().product();
            let padded = is_padded(ty);
            let bytes = ty.elem.dtype.bytes(cells as u64) as usize;
            // a group of one device has nothing to do
            if groups.iter().any(|g| g.len() > 1) {
                let whole = i.out.ty.elem.dtype.precision() == Precision::Whole;
                let ordered = !whole && groups.iter().any(|g| g.len() > 2) && i.op.reduce_order().is_some_and(|o| o.list().is_some());
                p.exchanges.push(Exchange { line, moves, of, reads, groups, pieces, ordered, cells, bytes, padded });
            }
        }
        let made = |v: &ValueName| system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name == *v).expect("a returned value is made");
        p.returns = system.returns.iter().map(|v| (p.whole.value(v).expect("it was made"), v.clone(), made(v).ty.clone())).collect();
        p.views = p.all_views();
        p.tables = Tables::of(&p);
        p.understood &= p.tables.complete;
        p.points = match p.all_halves() {
            Some(halves) => {
                p.halves = halves;
                points(&p)
            }
            None => vec![None; p.whole.all().len()],
        };
        p.blind = blind(p.whole.all(), &p.points);
        for e in p.whole.all() {
            p.parted.push(matches!(e.op.as_str(), "cut" | "join") || e.reads.iter().any(|r| p.parted[*r]));
        }
        for k in 0..p.devices {
            let all = p.names.values().flatten().filter(|(_, ty)| p.holds(ty, k)).map(|(_, ty)| p.fixed(ty, k)).collect::<Result<Vec<_>, _>>()?;
            p.own[k] = all.into_iter().flatten().collect();
        }
        Ok(p)
    }

    /// Whether this device has the values of this type.
    pub(crate) fn holds(&self, ty: &Type, device: usize) -> bool {
        self.machine.holds(&ty.owner, device).expect("all owners were looked at")
    }

    /// The inputs that a device loads under this name.
    pub(crate) fn loaded(&self, name: &str, device: usize) -> Vec<&(Id, Type)> {
        self.loads.get(name).into_iter().flatten().filter(|(_, ty)| self.holds(ty, device)).collect()
    }

    /// The names of all inputs that a device loads.
    pub(crate) fn names_of(&self, device: usize) -> impl Iterator<Item = &String> {
        self.loads.iter().filter(move |(_, l)| l.iter().any(|(_, ty)| self.holds(ty, device))).map(|l| l.0)
    }

    /// The results that a device has, in the order of the text.
    pub(crate) fn returned(&self, device: usize) -> Vec<&(Id, ValueName, Type)> {
        self.returns.iter().filter(|(.., ty)| self.holds(ty, device)).collect()
    }

    /// The first cell that a device has along each axis.
    pub(crate) fn start(&self, ty: &Type, device: usize) -> Result<Vec<usize>, Error> {
        let sizes = self.machine.local_shape(ty)?;
        ty.axes.iter().zip(sizes).map(|(a, n)| Ok(self.machine.piece(&a.split, device)? * n)).collect()
    }

    /// Which piece of a value of this type a device has.
    pub(crate) fn fixed(&self, ty: &Type, device: usize) -> Result<Fixed, Error> {
        let sizes = self.machine.local_shape(ty)?;
        let each = ty.axes.iter().zip(sizes).map(|(a, n)| {
            Ok((Digit::new(a.name.as_str(), n, self.machine.pieces(&a.split)?), self.machine.piece(&a.split, device)?))
        });
        Ok(merged_fixed(each.collect::<Result<Vec<_>, Error>>()?))
    }

    /// The piece of a device, with the axes in the order of the type.
    pub(crate) fn piece(&self, id: Id, ty: &Type, device: usize) -> Result<Piece, Error> {
        let sizes = self.machine.local_shape(ty)?;
        let dims = ty.axes.iter().zip(sizes).map(|(a, n)| if n == 1 { vec![] } else { vec![Digit::new(a.name.as_str(), 1, n)] }).collect();
        Ok(Piece { of: id, dims, fixed: self.fixed(ty, device)?, sums: vec![] })
    }

    /// How many cells of its piece a device has along each axis without the padding, which is at the end.
    pub(crate) fn kept(&self, ty: &Type, device: usize) -> Result<Vec<usize>, Error> {
        let (starts, sizes) = (self.start(ty, device)?, self.machine.local_shape(ty)?);
        Ok(ty.axes.iter().zip(starts.iter().zip(&sizes)).map(|(a, (start, n))| a.size.actual().map_or(*n, |all| all.saturating_sub(*start).min(*n))).collect())
    }

    /// The axes of an expression with their sizes, without padding. Their order says nothing.
    pub(crate) fn axes(&self, id: Id) -> Vec<(&str, usize)> {
        let axes = self.names[&id][0].1.axes.iter();
        axes.map(|a| (a.name.as_str(), a.size.actual().expect("all sizes were looked at"))).collect()
    }

    /// What the system calls it.
    pub(crate) fn name(&self, p: &Piece) -> String {
        let all = &self.names[&p.of];
        let (name, _) = all.iter().find(|(_, t)| is_partial(t) != p.sums.is_empty()).unwrap_or(&all[0]);
        if p.sums.is_empty() || all.iter().any(|(_, t)| is_partial(t)) { name.to_string() } else { format!("a part of the sum {name}") }
    }

    pub(crate) fn is_before(&self, a: &InstrRef, b: &InstrRef) -> bool {
        self.before.get(b).is_some_and(|all| all.contains(a))
    }

    fn all_views(&self) -> HashMap<Id, Vec<View>> {
        let mut views: HashMap<Id, Vec<View>> = HashMap::new();
        for (id, e) in self.whole.all().iter().enumerate() {
            if let ("join", Some((to, from))) = (e.op.as_str(), e.attrs.split_last()) {
                let mut first = 0;
                for (part, axis) in e.reads.iter().zip(from) {
                    first += self.part([id, *part], [to, axis], first, &mut views);
                }
            }
            let [of] = e.reads[..] else { continue };
            if let Some((digit, k)) = self.entry(e, of) {
                views.entry(id).or_default().push(View { of, table: vec![], entry: Entry::Is(digit.clone(), k) });
                views.entry(of).or_default().push(View { of: id, table: vec![], entry: Entry::Only(digit, k) });
            }
            if let ("cut", [axis, to, first]) = (e.op.as_str(), &e.attrs[..]) {
                let first = first.strip_prefix("from=").and_then(|k| k.parse().ok()).expect("a cut says where it begins");
                let name = to.split_once(':').expect("a cut has a size").0;
                self.part([of, id], [axis, name], first, &mut views);
            }
            let Some(table) = self.table(e, of) else { continue };
            views.entry(id).or_default().push(View { of, table: table.iter().map(|(a, b)| (b.clone(), a.clone())).collect(), entry: Entry::None });
            views.entry(of).or_default().push(View { of: id, table, entry: Entry::None });
        }
        views
    }

    /// Notes that the value `part` is the cells of `whole` from `first` on, along an axis that has a name in each. Returns how many. Cells that are no
    /// equal part of the axis have no digit, and are not noted.
    fn part(&self, [whole, part]: [Id; 2], [axis, name]: [&str; 2], first: usize, views: &mut HashMap<Id, Vec<View>>) -> usize {
        let size = |id: Id, axis: &str| self.axes(id).iter().find(|(a, _)| *a == axis).expect("the axis is there").1;
        let (all, n) = (size(whole, axis), size(part, name));
        if all.is_multiple_of(n) && first.is_multiple_of(n) {
            let (which, long, short) = (Digit::new(axis, n, all / n), Digit::new(axis, 1, n), Digit::new(name, 1, n));
            views.entry(whole).or_default().push(View { of: part, table: vec![(long.clone(), short.clone())], entry: Entry::Only(which.clone(), first / n) });
            views.entry(part).or_default().push(View { of: whole, table: vec![(short, long)], entry: Entry::Is(which, first / n) });
        }
        n
    }

    /// Which half of a rotated axis a cell is in, for each name of the axis. `None` if one axis is rotated in two ways.
    fn all_halves(&self) -> Option<Halves> {
        let mut halves = Halves::new();
        for e in self.whole.all().iter().filter(|e| e.op == "rotate_half") {
            let axes = self.axes(e.reads[0]);
            let axis = axes.iter().find(|(a, _)| e.attrs.iter().any(|x| x.strip_prefix("axis=") == Some(*a)));
            let digit = axis.map(|(a, n)| Digit::new(a, n / 2, 2))?;
            if halves.insert(digit.axis.clone(), digit.clone()).is_some_and(|d| d != digit) {
                return None;
            }
        }
        // the same digit under the other names of the axis
        loop {
            let tables = self.views.values().flatten().map(|v| &v.table);
            let new: Vec<Digit> = tables.flat_map(|t| halves.values().filter_map(|d| t.iter().find_map(|(from, to)| {
                let inner = d.inner.checked_div(from.inner)?;
                (from.axis == d.axis && d.inner.is_multiple_of(from.inner) && inner < from.count).then(|| Digit::new(&to.axis, to.inner * inner, 2))
            }))).filter(|d| halves.get(&d.axis) != Some(d)).collect();
            if new.is_empty() {
                return Some(halves);
            }
            if new.iter().any(|d| halves.contains_key(&d.axis) || new.iter().any(|e| e.axis == d.axis && e != d)) {
                return None;
            }
            halves.extend(new.into_iter().map(|d| (d.axis.clone(), d)));
        }
    }

    /// Which cells of what it reads a `select` is.
    fn entry(&self, e: &Expr, of: Id) -> Option<(Digit, usize)> {
        let ("select", [axis, index]) = (e.op.as_str(), &e.attrs[..]) else { return None };
        let axis = axis.strip_prefix("axis=")?;
        let size = self.axes(of).iter().find(|(a, _)| *a == axis)?.1;
        Some((Digit::new(axis, 1, size), index.strip_prefix("index=")?.parse().ok()?))
    }

    /// Which digit of what `e` reads is which digit of `e`. `None` if it does something with the cells.
    fn table(&self, e: &Expr, of: Id) -> Option<Vec<(Digit, Digit)>> {
        let axes = self.axes(of);
        let size = |a: &str| axes.iter().find(|(x, _)| *x == a).map(|x| x.1);
        let (one, parts): (&String, Vec<(&str, usize)>) = match (e.op.as_str(), &e.attrs[..]) {
            ("rename", [from, to]) => return Some(vec![(Digit::new(from, 1, size(from)?), Digit::new(to, 1, size(from)?))]),
            ("unflatten", [from, to @ ..]) => (from, to.iter().map(|t| t.split_once(':').and_then(|(a, n)| Some((a, n.parse().ok()?)))).collect::<Option<_>>()?),
            ("flatten", [from @ .., to]) => (to, from.iter().map(|a| Some((a.as_str(), size(a)?))).collect::<Option<_>>()?),
            _ => return None,
        };
        let mut inner = 1;
        let mut table = vec![];
        for (a, n) in parts.into_iter().rev() {
            let (joined, apart) = (Digit::new(one, inner, n), Digit::new(a, 1, n));
            table.push(if e.op == "flatten" { (apart, joined) } else { (joined, apart) });
            inner *= n;
        }
        Some(table)
    }

    /// The same tensor as a piece of everything that it is a piece of. Only the names of the axes differ.
    pub(crate) fn alike(&self, pieces: Vec<Piece>) -> Vec<Piece> {
        let mut seen: HashSet<Piece> = pieces.iter().cloned().collect();
        let (mut all, mut next) = (vec![], VecDeque::from(pieces));
        while let Some(p) = next.pop_front() {
            for view in self.views.get(&p.of).into_iter().flatten() {
                let piece = match &view.entry {
                    Entry::None => Some(p.clone()),
                    Entry::Only(digit, k) => p.without(digit, *k),
                    Entry::Is(digit, k) => Some(p.with(digit, *k)),
                };
                if let Some(other) = piece.and_then(|p| p.renamed(view.of, &view.table))
                    && seen.len() < VIEWS
                    && seen.insert(other.clone())
                {
                    next.push_back(other);
                }
            }
            all.push(p);
        }
        all
    }
}

/// All cells of an axis of this size.
pub(crate) fn full(axis: &str, size: usize) -> Dim {
    if size == 1 { vec![] } else { vec![Digit::new(axis, 1, size)] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(lines: &str) -> Result<Program, Error> {
        let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n\nprogram\n{lines}");
        Program::of(&System::parse("f", &text).unwrap(), &moonlet::ops::known())
    }

    /// Four devices divide 5 cells, padded to 8.
    #[test]
    fn cells_without_the_padding() {
        let p = program("  chip:ld1: load x ← ext → x : {t:5, h:3} f32 ^\n  chip:pd1: pad x axis=t 5→8 → y : {t:5▹8/chip, h:3} f32  after(chip:ld1)\n  return y\n").unwrap();
        let of = |device| p.kept(&p.returns[0].2, device).unwrap();
        assert_eq!([0, 1, 2, 3].map(of), [[2, 3], [2, 3], [1, 3], [0, 3]]);
        assert_eq!(p.axes(p.returns[0].0), [("t", 5), ("h", 3)]);
    }

    #[test]
    fn values_that_only_some_devices_have() {
        let p = program("  chip:ld1: load x ← ext → x : {t:4} f32 @chip:0\n  nvswitch:sd1: send x group=chip from=0 to=2 → y : {t:4} f32 @chip:2  after(chip:ld1)\n  chip:ld2: load w ← ext → w : {t:4} f32 @chip:2\n  chip:e1: mul y[t], w[t] → z : {t:4} f32 @chip:2  after(nvswitch:sd1, chip:ld2)\n  return x, z\n").unwrap();
        assert_eq!([0, 1, 2].map(|d| p.names_of(d).cloned().collect::<Vec<_>>()), [vec!["x".to_string()], vec![], vec!["w".into()]]);
        assert_eq!([0, 1, 2].map(|d| p.returned(d).iter().map(|r| r.1.to_string()).collect::<Vec<_>>()), [vec!["x".to_string()], vec![], vec!["z".into()]]);
        // the two others have nothing to do
        assert_eq!(p.exchanges[0].groups, [vec![0, 2], vec![], vec![0, 2], vec![]]);
    }

    #[test]
    fn a_size_that_is_known_later() {
        let e = program("  chip:ld1: load x ← ext → x : {t:..8} f32 ^\n  return x\n").err().unwrap();
        assert_eq!(e.to_string(), "chip:ld1: {t:..8} f32 ^ has an axis whose size is not known, which is not supported here yet");
    }
}
