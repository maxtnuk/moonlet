//! What the system says that every device does, in the form in which a run is compared with it.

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
const UNDERSTOOD: [&str; 20] = ["input", "matmul", "mul", "add", "sub", "div", "scale", "offset", "silu", "exp", "cos", "sin", "softmax", "top_k", "rmsnorm", "lookup", "convert", "rename", "flatten", "unflatten"];

/// More ways than these to name the axes of one tensor are not looked at.
const VIEWS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Moves {
    Reduce,
    Gather,
}

impl Moves {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Moves::Reduce => "all_reduce",
            Moves::Gather => "all_gather",
        }
    }
}

/// A line that communicates.
pub(crate) struct Exchange {
    pub(crate) line: InstrRef,
    pub(crate) moves: Moves,
    pub(crate) of: Id,
    pub(crate) reads: ValueName,
    /// By device: who takes part, and the piece that it gives.
    pub(crate) groups: Vec<Vec<usize>>,
    pub(crate) pieces: Vec<Fixed>,
    /// The line says in which order it adds, and another one could give other digits.
    pub(crate) ordered: bool,
    /// What each device gives.
    pub(crate) cells: usize,
    pub(crate) bytes: usize,
}

/// Expressions with the same cells as another one, and which digits of that one are which of theirs.
type Views = Vec<(Id, Vec<(Digit, Digit)>)>;

pub(crate) struct Program {
    pub(crate) whole: Whole,
    pub(crate) devices: usize,
    pub(crate) machine: Machine,
    /// The inputs, by the name that the line loads.
    pub(crate) loads: BTreeMap<String, Vec<(Id, Type)>>,
    /// In the order that all devices follow.
    pub(crate) exchanges: Vec<Exchange>,
    pub(crate) returns: (Id, ValueName, Type),
    /// Whether everything that it computes is known by the name that PyTorch has for it.
    pub(crate) understood: bool,
    /// Whether it loads a value without axes, which can be a number that a program writes in its text.
    pub(crate) has_numbers: bool,
    names: HashMap<Id, Vec<(ValueName, Type)>>,
    /// The lines before each line, also by way of others.
    before: HashMap<InstrRef, HashSet<InstrRef>>,
    /// What an expression is with its axes renamed, taken apart or joined, and back.
    views: HashMap<Id, Views>,
}

fn unsupported(at: impl ToString, what: impl ToString) -> Error {
    Error::Unsupported { at: at.to_string(), what: what.to_string() }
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
        let mut p = Program {
            devices: programs.len(),
            loads: BTreeMap::new(),
            exchanges: vec![],
            returns: (0, system.returns.clone(), system.program.instrs[0].instr.out.ty.clone()),
            understood: whole.all().iter().all(|e| UNDERSTOOD.contains(&e.op.as_str())),
            has_numbers: false,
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
                if o.ty.axes.iter().any(|a| a.size.actual().is_none() || a.size.is_padded()) {
                    return Err(unsupported(&line, format!("{} has an axis that is padded or whose size is not known", o.ty)));
                }
                if !o.ty.owner.is_empty() {
                    return Err(unsupported(&line, format!("only some devices have {}", o.name)));
                }
                let id = p.whole.value(&o.name).expect("every value of a system is an expression");
                p.names.entry(id).or_default().push((o.name.clone(), o.ty.clone()));
                if o.name == system.returns {
                    p.returns = (id, o.name.clone(), o.ty.clone());
                }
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
                _ => return Err(unsupported(&line, i.op.mnemonic())),
            };
            let reads = i.op.operands()[0].value.clone();
            let ty = programs[0].type_of(&reads).expect("a value is made before it is read");
            let groups = programs.iter().enumerate().map(|(k, d)| Ok(d.group(i, k)?.unwrap_or_default())).collect::<Result<Vec<_>, Error>>()?;
            let pieces = (0..p.devices).map(|k| p.fixed(ty, k)).collect::<Result<_, _>>()?;
            let cells: usize = p.machine.local_shape(ty)?.iter().product();
            let bytes = ty.elem.dtype.bytes(cells as u64) as usize;
            // a group of one device has nothing to do
            if groups.iter().any(|g| g.len() > 1) {
                let whole = i.out.ty.elem.dtype.precision() == Precision::Whole;
                let ordered = !whole && groups.iter().any(|g| g.len() > 2) && i.op.reduce_order().is_some_and(|o| o.list().is_some());
                p.exchanges.push(Exchange { line, moves, of: p.whole.value(&reads).expect("it was made"), reads, groups, pieces, ordered, cells, bytes });
            }
        }
        p.views = p.all_views();
        Ok(p)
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

    /// The axes of an expression with their sizes. Their order says nothing.
    pub(crate) fn axes(&self, id: Id) -> Vec<(&str, usize)> {
        let axes = self.names[&id][0].1.axes.iter();
        axes.map(|a| (a.name.as_str(), a.size.actual().expect("all sizes were looked at"))).collect()
    }

    /// What the system calls it.
    pub(crate) fn name(&self, p: &Piece) -> String {
        let partial = |t: &Type| matches!(&t.placement, Placement::Marks(m) if m.iter().any(|m| m.kind == MarkKind::Partial));
        let all = &self.names[&p.of];
        let (name, _) = all.iter().find(|(_, t)| partial(t) != p.sums.is_empty()).unwrap_or(&all[0]);
        if p.sums.is_empty() || all.iter().any(|(_, t)| partial(t)) { name.to_string() } else { format!("a part of the sum {name}") }
    }

    pub(crate) fn is_before(&self, a: &InstrRef, b: &InstrRef) -> bool {
        self.before.get(b).is_some_and(|all| all.contains(a))
    }

    fn all_views(&self) -> HashMap<Id, Views> {
        let mut views: HashMap<Id, Views> = HashMap::new();
        for (id, e) in self.whole.all().iter().enumerate() {
            let [of] = e.reads[..] else { continue };
            let Some(table) = self.table(e, of) else { continue };
            views.entry(id).or_default().push((of, table.iter().map(|(a, b)| (b.clone(), a.clone())).collect()));
            views.entry(of).or_default().push((id, table));
        }
        views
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
            for (id, table) in self.views.get(&p.of).into_iter().flatten() {
                if let Some(other) = p.renamed(*id, table)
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
