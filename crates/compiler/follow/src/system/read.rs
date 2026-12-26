//! How a [`Program`] is made from the text of a system.

use moonlet::{Axis, Instr, InstrRef, Loaded, Placement, System, Type, Value, ValueName};
use moonlet::dtype::Precision;
use moonlet::ops::{Instructions, Kind};
use moonlet_same::{Id, Whole};
use moonlet_split::{DeviceList, DeviceProgram, Values};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use crate::{Error, Input};
use crate::cells::Cells;
use crate::cells::number::{is_whole, number_of};
use crate::log::{Event, Log};
use crate::piece::digit::{Digit, Fixed};
use crate::system::{EntryOf, Exchange, Moves, Program};
use crate::system::chains::Chains;
use crate::system::filled::needed;
use crate::system::points::blind;
use crate::system::tables::{Table, Tables};
use crate::system::windows;

/// Instructions of which it is known here what PyTorch calls them. If a system has another one, a run can write it out in a way that
/// is not in the system, and still be right.
///
/// `top_k` is the name that files gave to `topk` before it was a standard instruction.
const UNDERSTOOD: [&str; 35] = ["input", "matmul", "mul", "add", "sub", "div", "reciprocal", "scale", "offset", "maximum", "minimum", "clamp_min", "clamp_max", "sqrt", "sum", "amax", "silu", "exp", "log", "erf", "cos", "sin", "softmax", "topk", "top_k", "rmsnorm", "rotate_half", "causal_inf", "position", "lookup", "select", "convert", "rename", "flatten", "unflatten"];

impl Error {
    fn unsupported(at: impl ToString, what: impl ToString) -> Error {
        Error::Unsupported { at: at.to_string(), what: what.to_string() }
    }
}

/// The same line as if every device had loaded the axes with padding whole, and a `pad` had taken the piece later. `None` without padding.
///
/// A right run can also load all of an input and take its piece itself, so what is said about both forms is asked:
///
/// ```text
/// load x ← ext → x : {t:3▹4/chip, h:2} f32   as it is
/// load x ← ext → x : {t:3, h:2} f32 ^        what this gives
/// ```
fn before_padding(i: &Instr) -> Option<Instr> {
    let Type { axes, placement, owner, .. } = &i.out.ty;
    if !i.out.ty.is_padded() {
        return None;
    }
    let own = |a: &Axis| if a.size.is_padded() { Axis { size: a.size.without_padding(), split: vec![], ..a.clone() } } else { a.clone() };
    let whole: Vec<Axis> = axes.iter().map(own).collect();
    let marked = if let Placement::Marks(all) = placement { &all[..] } else { &[] };
    let owned = owner.iter().map(|c| &c.digit);
    // every type names every level (N1)
    let levels: Vec<_> = axes.iter().flat_map(|a| &a.split).chain(owned.clone()).chain(marked.iter().map(|m| &m.digit)).cloned().collect();
    let elsewhere: Vec<_> = whole.iter().flat_map(|a| &a.split).chain(owned).cloned().collect();
    let ty = Type { placement: Placement::of(&levels, &elsewhere, &[]), axes: whole, ..i.out.ty.clone() };
    Some(Instr { out: Value { name: i.out.name.clone(), ty }, ..i.clone() })
}

impl Program {
    fn load(&mut self, i: &Instr, sources: &HashSet<String>) {
        let id = self.whole.value(&i.out.name).expect("a load is an expression");
        let Loaded { source, mut ty, .. } = i.loaded().expect("it is a load");
        let entry = i.loaded().and_then(|l| l.numbers()).expect("the loops are written out");
        let name = source.to_string();
        if entry.is_empty() {
            self.loads.entry(name.clone()).or_default().push((id, ty));
            self.whole_inputs.insert(name);
            return;
        }
        let (whole, mut of, mut without) = (ty.clone(), id, vec![]);
        // the expression is one `select` for each entry, the last one outside
        for (axis, _) in entry.iter().rev() {
            of = self.whole.all()[of].reads[0];
            without.push(*axis);
            ty.axes = whole.axes.iter().enumerate().filter(|(k, _)| !entry.iter().any(|e| e.0 == *k) || without.contains(k)).map(|a| a.1.clone()).collect();
            self.names.entry(of).or_default().push((source.clone(), ty.clone()));
        }
        let all = self.loads.entry(name.clone()).or_default();
        // several lines load entries of one input
        if !all.contains(&(of, whole.clone())) {
            all.push((of, whole.clone()));
        }
        let value = i.out.name.to_string();
        if sources.contains(&value) {
            self.whole_inputs.insert(name);
        } else {
            self.loads.entry(value.clone()).or_default().push((id, i.out.ty.clone()));
            self.entries.insert(value, EntryOf { source: name, ty: whole, entry });
        }
    }

    fn note_names(&mut self, i: &Instr, line: &InstrRef) -> Result<(), Error> {
        for o in i.outs() {
            if o.ty.axes.iter().any(|a| a.size.actual().is_none()) {
                return Err(Error::unsupported(line, format!("{} has an axis whose size is not known", o.ty)));
            }
            o.ty.owner.iter().try_for_each(|c| self.machine.index(0, &c.digit).map(|_| ()))?;
            for (a, n) in o.ty.axes.iter().zip(self.machine.local_shape(&o.ty)?).filter(|(a, _)| a.size.is_padded() && !a.split.is_empty()) {
                self.uneven.insert((Digit::new(a.name.as_str(), n, self.machine.pieces(&a.split)?), a.size.actual().expect("it was looked at")));
            }
            let id = self.whole.value(&o.name).expect("every value of a system is an expression");
            self.names.entry(id).or_default().push((o.name.clone(), o.ty.clone()));
        }
        Ok(())
    }

    /// A `pad` is the same expression as what it reads, so it is an input only if that is one.
    fn note_pad(&mut self, i: &Instr) {
        let id = self.whole.value(&i.out.name).expect("every value of a system is an expression");
        self.padded.entry(id).or_default().push(i.out.ty.clone());
        let of = self.entries.iter().find(|(value, _)| self.loads[*value].iter().any(|l| l.0 == id));
        if let Some((whole, input)) = of.and_then(|(_, e)| Some((e.whole_of(&i.out.ty), self.loads.get(&e.source)?.last()?.0))) {
            self.padded.entry(input).or_default().push(whole);
        }
    }

    /// `f = w[one=0]` and `y = f[k=1]` are kept as `w[k=1]` and then `[one=0]`, in the order of the axes, and no line makes `w[k=1]`.
    fn name_entries(&mut self) -> Result<(), Error> {
        for id in (0..self.whole.all().len()).filter(|id| !self.names.contains_key(id)).collect::<Vec<_>>() {
            let e = &self.whole.all()[id];
            let axis = if e.op == "select" { e.attrs[0].strip_prefix("axis=") } else { None };
            let without = |ty: &Type, axis: &str| ty.axes.iter().any(|a| a.name.as_str() == axis && a.split.is_empty()).then(|| Type { axes: ty.axes.iter().filter(|a| a.name.as_str() != axis).cloned().collect(), ..ty.clone() });
            let of = axis.and_then(|axis| Some((axis, self.names.get(&e.reads[0])?)));
            let names: Vec<_> = of.into_iter().flat_map(|(axis, all)| all.iter().filter_map(move |(name, ty)| Some((name.clone(), without(ty, axis)?)))).collect();
            if names.is_empty() {
                return Err(Error::unsupported("the plan", format!("a step {} {} that no line makes", e.op, e.attrs.join(" "))));
            }
            self.names.insert(id, names);
        }
        Ok(())
    }

    /// `None` if every group has a single device, which has nothing to do.
    fn exchange(&self, i: &Instr, line: InstrRef, moves: Moves, programs: &[(&DeviceProgram, Values)]) -> Result<Option<Exchange>, Error> {
        let reads = i.op.operands()[0].value.clone();
        let of = self.whole.value(&reads).expect("it was made");
        let ty = &self.names[&of].iter().rfind(|(v, _)| *v == reads).expect("a value is made before it is read").1;
        if moves == Moves::Send && ty.is_partial() {
            return Err(Error::unsupported(&line, format!("send of a part of the sum {reads}")));
        }
        // a device that has nothing of the value has nothing to do, and its program does not have the line
        let there = |k: usize| self.holds(ty, k) || moves == Moves::Send && self.holds(&i.out.ty, k);
        let group = |(k, (d, values)): (usize, &(&DeviceProgram, Values))| if there(k) { Ok(d.group_with(i, k, values)?.unwrap_or_default()) } else { Ok(vec![]) };
        let groups = programs.iter().enumerate().map(group).collect::<Result<Vec<_>, Error>>()?;
        let of_each = |ty| (0..self.devices).map(|k| self.fixed(ty, k)).collect::<Result<Vec<_>, _>>();
        let (pieces, after) = (of_each(ty)?, of_each(&i.out.ty)?);
        let cells: usize = self.machine.local_shape(ty)?.iter().product();
        let bytes = ty.elem.dtype.bytes(cells as u64) as usize;
        let whole = i.out.ty.elem.dtype.precision() == Precision::Integer;
        let ordered = !whole && groups.iter().any(|g| g.len() > 2) && i.op.reduce_order().is_some_and(|o| o.list().is_some());
        let padded = ty.is_padded();
        Ok(groups.iter().any(|g| g.len() > 1).then_some(Exchange { line, moves, of, reads, makes: i.out.name.clone(), next: None, groups, pieces, after, ordered, cells, bytes, padded }))
    }

    pub(crate) fn of(system: &System, known: &Instructions) -> Result<Program, Error> {
        let system = system.clone().unroll()?;
        let whole = Whole::of(&system, known)?;
        let files = moonlet_split::split_with(&system.to_string(), known)?;
        let list = DeviceList::parse(moonlet_split::DEVICES, &files[moonlet_split::DEVICES])?;
        let programs = list.devices.iter().map(|l| {
            let name = format!("{}{}", l.program, moonlet_split::PROGRAM);
            DeviceProgram::parse_with(&name, &files[&name], known)
        });
        let programs = programs.collect::<Result<Vec<_>, _>>()?;
        let machine = programs[0].machine.clone();
        let infinite = whole.all().iter().any(|e| number_of(&e.attrs, "by").is_some_and(f64::is_infinite));
        let mut p = Program {
            devices: programs.len(),
            loads: BTreeMap::new(),
            padded: HashMap::new(),
            entries: BTreeMap::new(),
            whole_inputs: BTreeSet::new(),
            exchanges: vec![],
            returns: vec![],
            lines: vec![],
            line_of: HashMap::new(),
            understood: !infinite,
            functions: BTreeSet::new(),
            infinite,
            has_numbers: false,
            truths: BTreeSet::new(),
            had: BTreeMap::new(),
            chains: Chains::of(whole.all()),
            tables: Tables::none(),
            windows: vec![],
            points: vec![],
            blind: vec![],
            parted: vec![],
            halves: BTreeMap::new(),
            own: vec![Fixed::new(); programs.len()],
            uneven: BTreeSet::new(),
            names: HashMap::new(),
            after: HashMap::new(),
            views: HashMap::new(),
            whole,
            machine,
        };
        let programs: Vec<_> = programs.iter().map(|d| (d, d.values())).collect();
        let sources: HashSet<String> = system.program.instrs.iter().filter_map(|l| Some(l.instr.loaded()?.source.to_string())).collect();
        for placed in &system.program.instrs {
            let i = &placed.instr;
            let line = InstrRef { section: None, binary: placed.binary.clone(), id: i.id.clone() };
            p.after.insert(line.clone(), i.after.clone());
            let load = if matches!(i.op.kind(), Kind::Load { .. }) { before_padding(i) } else { None };
            if let Some(whole) = &load {
                p.note_names(whole, &line)?;
                p.load(whole, &sources);
            }
            p.note_names(i, &line)?;
            if i.op.mnemonic() == "pad" || load.is_some() {
                p.note_pad(i);
            }
            p.add_line(i);
            let moves = match (i.op.kind(), i.op.mnemonic()) {
                (Kind::Load { .. }, _) => {
                    p.has_numbers |= i.out.ty.axes.is_empty();
                    if load.is_none() {
                        p.load(i, &sources);
                    }
                    continue;
                }
                (Kind::Compute, _) | (_, "copy") => continue,
                (Kind::Collective(_), "all_reduce" | "switch_reduce") => Moves::Reduce,
                (Kind::Collective(_), "all_gather") => Moves::Gather,
                (Kind::Collective(_), "all_to_all") => Moves::Swap,
                (Kind::Send { .. }, _) => Moves::Send,
                _ => return Err(Error::unsupported(&line, i.op.mnemonic())),
            };
            p.exchanges.extend(p.exchange(i, line, moves, &programs)?);
        }
        let made = |v: &ValueName| system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name == *v).expect("a returned value is made");
        p.returns = system.returns.iter().map(|v| (p.whole.value(v).expect("it was made"), v.clone(), made(v).ty.clone())).collect();
        p.link_steps(system.program.instrs.iter().map(|l| &l.instr));
        p.name_entries()?;
        p.views = p.all_views();
        p.tables = Tables::of(&p);
        p.windows = windows::all(&p);
        p.understood &= p.tables.complete && p.others().is_empty();
        p.set_points();
        for e in p.whole.all() {
            p.parted.push(matches!(e.op.as_str(), "cut" | "join") || e.reads.iter().any(|r| p.parted[*r]));
        }
        for k in 0..p.devices {
            let all = p.names.values().flatten().filter(|(_, ty)| p.holds(ty, k)).map(|(_, ty)| p.fixed(ty, k)).collect::<Result<Vec<_>, _>>()?;
            p.own[k] = all.into_iter().flatten().collect();
        }
        Ok(p)
    }

    /// The instructions of which it is not known here what PyTorch calls them.
    fn others(&self) -> BTreeSet<String> {
        self.whole.all().iter().map(|e| &e.op).filter(|op| !UNDERSTOOD.contains(&op.as_str())).cloned().collect()
    }

    /// With functions of the run that stand for instructions. If a rank calls one for every line, no line is left that it could write out.
    pub(crate) fn with_functions(mut self, logs: &[Log]) -> Program {
        let lines = |op: &str, k: usize| self.lines_of(op, k);
        let all = |op: &String| self.lines.iter().any(|l| l.op == *op) && logs.iter().all(|l| l.calls_of(op) >= lines(op, l.rank).max(1));
        let others = self.others();
        let functions: BTreeSet<String> = others.iter().filter(|op| all(op)).cloned().collect();
        self.understood |= !self.infinite && self.tables.complete && functions == others;
        self.functions = functions;
        self.set_points();
        self
    }

    /// With the integer inputs that are `bool` on every rank that names them. The formula of a plan can be right for 0 and 1 alone: `log(mask)`, which
    /// is −∞ and 0.
    pub(crate) fn with_truths(mut self, logs: &[Log]) -> Program {
        let (mut truths, mut others) = (BTreeSet::new(), BTreeSet::new());
        for event in logs.iter().flat_map(|l| &l.events) {
            let Event::Input { name, tensor, .. } = event else { continue };
            for (id, _) in self.loads.get(name).into_iter().flatten() {
                (if tensor.dtype == "bool" { &mut truths } else { &mut others }).insert(self.input_of(*id));
            }
        }
        self.truths = truths.into_iter().filter(|id| !others.contains(id) && is_whole(&self.whole.all()[*id].elem)).collect();
        self.set_points();
        self
    }

    /// With the numbers that the run had, in the order of the axes of each input.
    pub(crate) fn with_numbers_had(mut self, all: Vec<(Input, Vec<f64>)>) -> Program {
        for (i, numbers) in all {
            let axes: Vec<(String, usize)> = i.ty.axes.iter().zip(&i.block).map(|(a, r)| (a.name.to_string(), r.len())).collect();
            let cells = Cells::of(axes.iter().map(|a| a.1).collect(), numbers.into_iter().map(|n| (n, 0.0)).collect());
            for (id, _) in &self.loads[&i.name] {
                self.had.insert(*id, (i.name.clone(), Table { axes: axes.clone(), cells: cells.clone() }));
            }
        }
        self
    }

    /// The inputs with whole numbers that this value is computed from. Not those that are true or false: no program has a mask as a number.
    pub(crate) fn numbers_of(&self, id: Id) -> BTreeSet<Id> {
        let all = self.whole.all();
        let from = needed(id, |k| if self.had.contains_key(&k) { vec![] } else { all[k].reads.clone() });
        from.into_iter().filter(|k| is_whole(&all[*k].elem) && (self.had.contains_key(k) || all[*k].op == "input") && !self.truths.contains(&self.input_of(*k))).collect()
    }

    /// Whether `want` reads a row of `own` at a number of an input. A program that has this number in its text gets the same cells, as `cache[3]`.
    pub(crate) fn is_row_of(&self, want: Id, own: Id) -> bool {
        let all = self.whole.all();
        let rows = needed(want, |k| all[k].reads.clone()).into_iter().filter(|k| *k != own && matches!(all[*k].op.as_str(), "lookup" | "update"));
        rows.into_iter().any(|k| !self.numbers_of(k).is_empty() && needed(k, |k| all[k].reads.clone()).contains(&own))
    }

    fn set_points(&mut self) {
        self.points = match self.all_halves() {
            Some(halves) => {
                self.halves = halves;
                self.all_points()
            }
            None => vec![None; self.whole.all().len()],
        };
        self.blind = blind(self.whole.all(), &self.points, &self.truths);
    }
}
