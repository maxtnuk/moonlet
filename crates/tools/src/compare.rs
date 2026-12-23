//! `moonlet compare`: whether a changed system still computes the values of a reference.

use crate::error::Error;
use crate::given::{folders, format, whole, Given, Work};
use crate::json::{list, number, or_null, text};
use moonlet::dtype::Precision;
use moonlet::ops::Kind;
use moonlet::{Digit, InstrRef, MarkKind, Name, Placement, ReduceOrder, Size, SystemFile, Type, Value, ValueName};
use moonlet_cpu::Cpu;
use moonlet_device::{Parts, Start, Tensor};
use moonlet_runtime::{assemble, npy, Reason, Watch};
use moonlet_split::DeviceProgram;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The option of a device that keeps its values. Only this module gives it.
pub const VALUES: &str = "--values";

/// How far a cell may be off, as a part of the largest absolute value of the reference, if nothing else is asked for and all
/// results are `f64`. For other element types see [`Rounding::of`].
///
/// Rounding in another order changes a sum of n products by about √n·ε of its size, at most n·ε, with ε = 1.1e-16. A mistake
/// changes random inputs' results by about their own size. This is far from both.
const TOLERANCE: f64 = 1e-10;

/// What rounding explains.
#[derive(Debug, Clone, Copy)]
struct Rounding {
    /// How far a cell may be off, as a part of the largest one.
    tolerance: f64,
    /// The rounding of one number, as a part of its size: 2⁻⁵³ for `f64`.
    unit: f64,
    /// Whether somebody asked for this tolerance.
    asked: bool,
}

/// The most that one cell is expected to be off, in roundings of a typical cell.
const ROUNDINGS: f64 = 8.0;

impl Rounding {
    /// The element type with the fewest digits decides, of all that is computed in the two systems. If nothing else is asked for,
    /// the tolerance leaves the same part of its digits as [`TOLERANCE`] does of the 53 of `f64`: 3e-5 for `f32`, 0.8 % for `f16`, 3 %
    /// for `bf16`. Whole numbers have to be equal. An instruction that rounds nothing ([`exact`](moonlet::ops::ForTools::exact))
    /// does not count, whatever type it moves.
    fn of(sides: [&Given; 2], asked: Option<f64>) -> Rounding {
        let lines = sides.iter().flat_map(|g| &g.parts.devices).flat_map(|d| d.program.instrs());
        let computed = lines.filter(|i| matches!(i.op.kind(), Kind::Compute) && !i.op.def().for_tools().exact);
        let digits = computed.flat_map(|i| i.outs()).filter_map(|o| match o.ty.elem.dtype.precision() {
            Precision::Digits(n) => Some(n.min(DOUBLE)),
            Precision::Whole => None,
        });
        let digits = digits.min().unwrap_or(DOUBLE);
        let whole = sides.iter().any(|g| g.parts.returns.iter().all(|v| v.ty.elem.dtype.precision() == Precision::Whole));
        let tolerance = if whole { 0.0 } else { TOLERANCE.powf(digits as f64 / DOUBLE as f64) };
        Rounding { tolerance: asked.unwrap_or(tolerance), unit: 0.5f64.powi(digits as i32), asked: asked.is_some() }
    }

    /// The same for one of several results: whole numbers have to be equal, whatever type the others have.
    fn within(self, ty: &Type) -> Rounding {
        let whole = !self.asked && ty.elem.dtype.precision() == Precision::Whole;
        Rounding { tolerance: if whole { 0.0 } else { self.tolerance }, ..self }
    }
}

/// The digits of `f64`.
const DOUBLE: u32 = 53;

/// If more than one cell in this many is only equal because others are much larger, the comparison proves nothing.
const HIDDEN: usize = 100;

/// Where the inputs come from.
pub enum Inputs {
    Folder(PathBuf),
    Seeds(Vec<u64>),
}

/// The answer, from the weakest to the strongest: with several seeds or results, the largest counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    Same,
    NothingProven,
    Different,
}

impl Verdict {
    fn name(self) -> &'static str {
        match self {
            Verdict::Same => "same",
            Verdict::NothingProven => "nothing proven",
            Verdict::Different => "different",
        }
    }
}

/// One cell of both results.
#[derive(Debug, Clone, PartialEq)]
struct Cell {
    at: Vec<usize>,
    reference: f64,
    changed: f64,
}

impl Cell {
    /// Infinite if only one of the two is a finite number.
    fn difference(&self) -> f64 {
        difference(self.reference, self.changed)
    }
}

fn difference(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    if d.is_nan() { f64::INFINITY } else { d }
}

/// Two results next to each other.
#[derive(Debug)]
struct Comparison {
    verdict: Verdict,
    /// Why the comparison proves nothing.
    why: Option<String>,
    /// The cell that is furthest off. `None` if there are no cells to compare.
    worst: Option<Cell>,
    allowed: f64,
    same_bits: bool,
    /// Cells that differ by more than the tolerance of their own size and than the rounding of a typical cell, but not by more
    /// than the tolerance of the largest one.
    hidden: usize,
}

/// Compares two values of the same shape, cell by cell.
fn compare(reference: &Tensor, changed: &Tensor, Rounding { tolerance, unit, .. }: Rounding) -> Comparison {
    let (a, b) = (reference.data(), changed.data());
    let largest = a.iter().filter(|x| x.is_finite()).fold(0.0f64, |m, x| m.max(x.abs()));
    let allowed = tolerance * largest;
    let cell = |k: usize| Cell { at: place(reference.shape(), k), reference: a[k], changed: b[k] };
    // no number, or the same infinity, on both sides: nobody can say whether they are equal
    let blind = |k: &usize| !a[*k].is_finite() && (a[*k] == b[*k] || a[*k].is_nan() && b[*k].is_nan());
    let mut worst: Option<(usize, f64)> = None;
    for k in (0..a.len()).filter(|k| !blind(k)) {
        let d = difference(a[k], b[k]);
        if worst.is_none_or(|w| d > w.1) {
            worst = Some((k, d));
        }
    }
    let off = |k: &usize| difference(a[*k], b[*k]);
    // a small cell can be the sum of large ones, and is then off by the rounding of those
    let noise = ROUNDINGS * unit * median(a);
    let hidden = (0..a.len()).filter(|k| !blind(k) && off(k) <= allowed && off(k) > (tolerance * a[*k].abs().max(b[*k].abs())).max(noise)).count();
    let first = (0..a.len()).find(blind);
    let why = if worst.is_some_and(|w| w.1 > allowed) {
        None
    } else if let Some(k) = first {
        Some(format!("both results have {} at the same place, {:?}, so what was computed there is lost", a[k], cell(k).at))
    } else if a.is_empty() {
        Some("the result has no cells".to_string())
    } else if largest == 0.0 {
        Some("every cell of the result is 0, which many wrong programs give too".to_string())
    } else if a.len() > 1 && a.iter().all(|x| *x == a[0]) {
        Some(format!("every cell of the result is {}, so cells in the wrong place would not show", a[0]))
    } else if hidden * HIDDEN > a.len() {
        Some(format!("{hidden} of {} cells are only within the tolerance because the largest cell is so much larger ({largest:?})", a.len()))
    } else {
        None
    };
    let verdict = match &why {
        Some(_) => Verdict::NothingProven,
        None if worst.is_some_and(|w| w.1 > allowed) => Verdict::Different,
        None => Verdict::Same,
    };
    Comparison { verdict, why, worst: worst.map(|w| cell(w.0)), allowed, same_bits: reference.same_bits(changed), hidden }
}

/// The absolute value that half of the finite cells do not reach; the lower one of two.
fn median(cells: &[f64]) -> f64 {
    let mut sizes: Vec<f64> = cells.iter().filter(|x| x.is_finite()).map(|x| x.abs()).collect();
    if sizes.is_empty() {
        return 0.0;
    }
    let middle = (sizes.len() - 1) / 2;
    *sizes.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// The coordinates of cell number `k`.
fn place(shape: &[usize], mut k: usize) -> Vec<usize> {
    let mut at: Vec<_> = shape.iter().rev().map(|n| (k % n, k /= n).0).collect();
    at.reverse();
    at
}

/// A value that both files have under the same name, and that is not the same.
struct Suspect {
    name: String,
    /// The instructions that make it, in the reference and in the changed file.
    by: [String; 2],
    comparison: Comparison,
    ty: Type,
}

/// One returned value, from one set of inputs.
struct Pair {
    /// The number of the set, and its seed if it has one.
    set: usize,
    seed: Option<u64>,
    /// The number of the value in `return`.
    result: usize,
    comparison: Comparison,
}

/// What the whole comparison found.
struct Found {
    each: Vec<Pair>,
    returns: Vec<Value>,
    suspect: Option<Suspect>,
    /// How many values, apart from the results, have the same name in both files.
    shared: usize,
    notes: Vec<String>,
    tolerance: f64,
}

/// Compares two system files and prints what it found; the last line is JSON. `true` if the results are the same. An error is a
/// file that cannot be read.
pub fn run(files: [&str; 2], inputs: &Inputs, tolerance: Option<f64>) -> Result<bool, Error> {
    let read = |f: &str| std::fs::read_to_string(f).map_err(Error::io(f));
    let texts = [read(files[0])?, read(files[1])?];
    let seeds = match inputs {
        Inputs::Seeds(s) => s.clone(),
        Inputs::Folder(_) => vec![],
    };
    let head = |tolerance: Option<f64>| format!("\"tolerance\": {}, \"seeds\": {}", or_null(tolerance.map(number)), list(seeds.iter().map(|s| s.to_string())));
    match both(files, &texts, inputs, tolerance) {
        Err(why) => {
            println!("not compared: {why}");
            println!("{{\"result\": \"not compared\", \"why\": {}, {}}}", text(&why.to_string()), head(tolerance));
            Ok(false)
        }
        Ok(found) => Ok(report(&found, &head(Some(found.tolerance)))),
    }
}

fn both(files: [&str; 2], texts: &[String; 2], inputs: &Inputs, asked: Option<f64>) -> Result<Found, Error> {
    let work = Work::new("compare")?;
    let reference = Given::split(files[0], &texts[0], &work.path("reference"))?;
    let changed = Given::split(files[1], &texts[1], &work.path("changed"))?;
    comparable(&reference, &changed)?;
    let rounding = Rounding::of([&reference, &changed], asked);
    let mut notes = vec![];
    if texts[0] == texts[1] {
        notes.push("the two files are the same text, so this only shows that a run can be repeated".to_string());
    }
    let sets = match inputs {
        Inputs::Folder(f) => {
            for (name, ty) in &reference.inputs {
                let x = npy::read(&moonlet_runtime::input(f, name), &moonlet_runtime::whole_shape(ty)?, &format(ty)?)?;
                if x.data().len() > 1 && x.data().iter().all(|c| c.to_bits() == x.data()[0].to_bits()) {
                    notes.push(format!("every cell of the input {name} is {}, so cells taken from the wrong place would not show", x.data()[0]));
                }
            }
            vec![(None, f.clone())]
        }
        Inputs::Seeds(seeds) => {
            // a row number that both systems can read, also if only one of them uses the input as ids
            let mut ids = reference.ids.clone();
            for (name, other) in &changed.ids {
                ids.entry(name.clone()).and_modify(|n| *n = n.and(*other)).or_insert(*other);
            }
            let set = |s: &u64| {
                let folder = work.path(&format!("inputs-{s}"));
                reference.random(*s, &ids, &folder).map(|_| (Some(*s), folder))
            };
            seeds.iter().map(set).collect::<Result<_, _>>()?
        }
    };
    moonlet_device::output::say_imitated(reference.parts.devices.iter().chain(&changed.parts.devices));
    let names = ["the reference", "the changed file"];
    let sides = [&reference, &changed];
    let results = |set: usize, inputs: &Path, keep: bool| -> Result<[Vec<Tensor>; 2], Error> {
        let one = |k: usize| {
            let (out, values) = (work.path(&format!("out-{k}-{set}-{keep}")), values(&work, k));
            let more = if keep { vec![VALUES.to_string(), values.to_str().ok_or(Error::NotUnicode)?.to_string()] } else { vec![] };
            let run = sides[k].parts.run_all_with(&sides[k].dir, &folders(inputs, out), &Cpu, |_| Start::Myself(more.clone()), |_| ());
            run.map_err(|e| Error::DidNotRun { which: names[k], error: Box::new(e.into()) })
        };
        Ok([one(0)?, one(1)?])
    };
    let mut each = vec![];
    for (k, (seed, inputs)) in sets.iter().enumerate() {
        let [a, b] = results(k, inputs, false)?;
        for (result, (v, (a, b))) in reference.parts.returns.iter().zip(a.iter().zip(&b)).enumerate() {
            each.push(Pair { set: k, seed: *seed, result, comparison: compare(a, b, rounding.within(&v.ty)) });
        }
    }
    if each.iter().any(|e| !e.comparison.same_bits) {
        notes.extend(orders([(files[0], &texts[0]), (files[1], &texts[1])])?);
    }
    let mut found = Found { each, returns: reference.parts.returns.clone(), suspect: None, shared: 0, notes, tolerance: rounding.tolerance };
    if let Some(k) = found.each.iter().find(|e| e.comparison.verdict == Verdict::Different).map(|e| e.set) {
        // the same run again, which gives the same bits, and now the devices keep all values
        results(k, &sets[k].1, true)?;
        (found.suspect, found.shared) = suspect(&work, texts, sides, rounding)?;
    }
    Ok(found)
}

/// The sums that have the same name in both files and add in another order. That explains last digits.
fn orders(files: [(&str, &str); 2]) -> Result<Vec<String>, Error> {
    let of = |(name, text): (&str, &str)| -> Result<BTreeMap<String, ReduceOrder>, Error> {
        let file = SystemFile::parse(name, text)?;
        let mut all = BTreeMap::new();
        for s in &file.sections {
            for p in s.program.every() {
                if let Some(o) = p.instr.op.reduce_order() {
                    all.insert(InstrRef { section: s.name().cloned(), binary: p.binary.clone(), id: p.instr.id.clone() }.to_string(), o.clone());
                }
            }
        }
        Ok(all)
    };
    let (reference, changed) = (of(files[0])?, of(files[1])?);
    let both = reference.iter().filter_map(|(at, a)| Some((at, a, changed.get(at)?)));
    // two devices add in only one way
    let other = both.filter(|(_, a, b)| a != b && [a, b].iter().any(|o| o.list().is_some() && o.places().is_some_and(|p| p.len() > 2)));
    Ok(other.map(|(at, a, b)| format!("{at} has order={a} in the reference and order={b} in the changed file, so the last digits can differ")).collect())
}

/// An error if the systems do not have the same inputs and the same kind of results.
fn comparable(reference: &Given, changed: &Given) -> Result<(), Error> {
    let mut wrong = vec![];
    for (name, ty) in &reference.inputs {
        let ty = whole(ty)?;
        match changed.inputs.get(name).map(whole).transpose()? {
            None => wrong.push(format!("the input {name} : {ty} is only in the reference")),
            Some(other) if other != ty => wrong.push(format!("the input {name} is {ty} in the reference and {other} in the changed file")),
            Some(_) => {}
        }
    }
    let new = changed.inputs.iter().filter(|(name, _)| !reference.inputs.contains_key(*name));
    for (name, ty) in new {
        wrong.push(format!("the input {name} : {} is only in the changed file", whole(ty)?));
    }
    let results = |g: &Given| g.parts.returns.iter().map(|v| Ok(format!("{} : {}", v.name, whole(&v.ty)?))).collect::<Result<Vec<_>, Error>>();
    let (a, b) = (results(reference)?, results(changed)?);
    if a != b {
        let is = if a.len() == 1 && b.len() == 1 { "result is" } else { "results are" };
        wrong.push(format!("the {is} {} in the reference and {} in the changed file", a.join(", "), b.join(", ")));
    }
    if wrong.is_empty() { Ok(()) } else { Err(Error::NotComparable { wrong }) }
}

/// The folder for the values of the reference (0) or the changed file (1).
fn values(work: &Work, side: usize) -> PathBuf {
    work.path(&format!("values-{side}"))
}

/// Keeps every value that a device makes.
pub struct Keep<'a> {
    program: &'a DeviceProgram,
    folder: PathBuf,
}

impl Keep<'_> {
    pub fn new<'a>(program: &'a DeviceProgram, values: &Path, device: usize) -> Result<Keep<'a>, Error> {
        let folder = values.join(format!("device{device}"));
        std::fs::create_dir_all(&folder).map_err(Error::io(&folder))?;
        Ok(Keep { program, folder })
    }
}

impl Watch for Keep<'_> {
    fn before(&mut self, _: usize) {}

    fn after(&mut self, line: usize, made: &[Tensor]) -> Result<(), Reason> {
        let outs = self.program.steps[line].placed.instr.outs();
        outs.zip(made).try_for_each(|(o, x)| Ok(npy::write(&self.folder.join(format!("{}.npy", o.name)), x, &format(&o.ty)?)?))
    }
}

fn partial(ty: &Type) -> Vec<&Digit> {
    match &ty.placement {
        Placement::Full => vec![],
        Placement::Marks(marks) => marks.iter().filter(|m| m.kind == MarkKind::Partial).map(|m| &m.digit).collect(),
    }
}

/// The first value of the reference, in the order of its file, that has another value under the same name in the changed file.
/// Also says how many values have the same name and could be compared, the results not counted.
fn suspect(work: &Work, texts: &[String; 2], sides: [&Given; 2], rounding: Rounding) -> Result<(Option<Suspect>, usize), Error> {
    let system = SystemFile::parse("reference", &texts[0])?.unroll_layers()?;
    let mut shared = 0;
    let mut first = None;
    let order = system.order();
    let made = order.iter().map(|(section, at)| (&system.sections[*section], *at));
    for (section, name) in made.flat_map(|(s, at)| s.program.instrs[at].instr.outs().map(move |o| (s, &o.name))) {
        let side = |k: usize| value(&sides[k].parts, section.name(), name, &values(work, k));
        let (Some(a), Some(b)) = (side(0)?, side(1)?) else { continue };
        if a.axes != b.axes {
            continue; // the name means something else
        }
        shared += usize::from(!section.returns.contains(name));
        let comparison = compare(&a.value, &b.value, rounding);
        if first.is_none() && comparison.verdict == Verdict::Different {
            let name = section.name().map_or(name.to_string(), |s| format!("{s}/{name}"));
            first = Some(Suspect { name, by: [a.by.to_string(), b.by.to_string()], comparison, ty: a.ty });
        }
    }
    Ok((first, shared))
}

/// A whole value without its padding, put together from the pieces of all devices.
struct Whole {
    value: Tensor,
    /// Names and sizes without padding.
    axes: Vec<(Name, usize)>,
    ty: Type,
    by: InstrRef,
}

/// `None` if no device has the value, or if its type does not say what the whole value is.
fn value(parts: &Parts, section: Option<&Name>, name: &ValueName, values: &Path) -> Result<Option<Whole>, Error> {
    let mut found = None;
    // the numbers along the digits of a partial sum → the pieces of that summand
    let mut summands: BTreeMap<Vec<usize>, Vec<(usize, Tensor)>> = BTreeMap::new();
    for (device, d) in parts.devices.iter().enumerate().filter(|(_, d)| d.program.section.as_ref() == section) {
        let p = &d.program;
        let file = values.join(format!("device{device}/{name}.npy"));
        let mut made = p.steps.iter().filter(|s| s.section == p.section).flat_map(|s| s.placed.instr.outs().map(move |o| (s, o)));
        let Some((s, out)) = made.find(|(_, o)| o.name == *name).filter(|_| file.exists()) else { continue };
        let ty = &out.ty;
        // between the stages of a reduction, the devices of a group already have the same sum, and adding them would count it twice
        if !partial(ty).is_empty() && p.members(s, device)?.is_some() {
            return Ok(None);
        }
        let local = p.local(device)?;
        let key = partial(ty).iter().map(|d| p.machine.index(local, d)).collect::<Result<_, _>>()?;
        summands.entry(key).or_default().push((local, npy::read(&file, &p.machine.local_shape(ty)?, &format(ty)?)?));
        found.get_or_insert((p, ty, s.id()));
    }
    let Some((p, ty, by)) = found else { return Ok(None) };
    let complete = Type { placement: Placement::Full, ..ty.clone() };
    let mut sum: Option<Tensor> = None;
    for pieces in summands.values() {
        let x = assemble(&p.machine, &complete, pieces)?;
        match &mut sum {
            None => sum = Some(x),
            Some(sum) => sum.data_mut().iter_mut().zip(x.data()).for_each(|(a, b)| *a += b),
        }
    }
    let none = |s: Size| if s.bound().is_some() { Error::SizeAtStart { ty: ty.clone().into() } } else { Error::NoSize { ty: ty.clone().into() } };
    let axes = ty.axes.iter().map(|a| Ok((a.name.clone(), a.size.actual().ok_or_else(|| none(a.size))?))).collect::<Result<Vec<_>, Error>>()?;
    let block: Vec<_> = axes.iter().map(|(_, n)| 0..*n).collect();
    Ok(sum.map(|x| Whole { value: x.block(&block), axes, ty: ty.clone(), by }))
}

/// `y[tok 3, ffn 5]`.
fn cell_name(name: impl std::fmt::Display, ty: &Type, at: &[usize]) -> String {
    let axes: Vec<_> = ty.axes.iter().zip(at).map(|(a, k)| format!("{} {k}", a.name)).collect();
    format!("{name}[{}]", axes.join(", "))
}

fn cell_json(ty: &Type, c: &Cell) -> String {
    let axes: Vec<_> = ty.axes.iter().zip(&c.at).map(|(a, k)| format!("{}: {k}", text(a.name.as_str()))).collect();
    format!("\"cell\": {{{}}}, \"reference\": {}, \"changed\": {}", axes.join(", "), number(c.reference), number(c.changed))
}

/// Prints everything. `true` if the results are the same.
fn report(f: &Found, head: &str) -> bool {
    for Pair { seed, result, comparison: c, .. } in &f.each {
        let of = &f.returns[*result];
        let seed = seed.map_or(String::new(), |s| format!("seed {s}: "));
        let name = if f.returns.len() > 1 { format!("{}: ", of.name) } else { String::new() };
        println!("{seed}{name}{}", c.verdict.name());
        if let Some(why) = &c.why {
            println!("  {why}");
        }
        if let Some(w) = &c.worst {
            let bits = if c.same_bits { ", all bits are equal" } else { "" };
            println!("  largest difference {:?} at {}: reference {}, changed {}; allowed {:?}{bits}", w.difference(), cell_name(&of.name, &of.ty, &w.at), w.reference, w.changed, c.allowed);
        }
        if c.hidden > 0 && c.verdict == Verdict::Same {
            println!("  {} cells are off by more than the tolerance of their own size, and only within that of the largest cell", c.hidden);
        }
    }
    // the worst verdict, and of those the one that is furthest off
    let part = |c: &Comparison| c.worst.as_ref().map_or(0.0, |w| if w.difference() == 0.0 { 0.0 } else { w.difference() / c.allowed });
    let last = f.each.iter().max_by(|a, b| a.comparison.verdict.cmp(&b.comparison.verdict).then(part(&a.comparison).total_cmp(&part(&b.comparison))));
    let Pair { seed, result, comparison: c, .. } = last.expect("there is at least one set of inputs");
    let of = &f.returns[*result];
    let first = match &f.suspect {
        None => "null".to_string(),
        Some(s) => {
            let w = s.comparison.worst.as_ref().expect("a different value has a cell that differs");
            println!("first value of the same name that differs: {}, made by {} in the reference and {} in the changed file", s.name, s.by[0], s.by[1]);
            println!("  largest difference {:?} at {}; allowed {:?}", w.difference(), cell_name(&s.name, &s.ty, &w.at), s.comparison.allowed);
            format!("{{\"value\": {}, \"reference_by\": {}, \"changed_by\": {}, {}}}", text(&s.name), text(&s.by[0]), text(&s.by[1]), cell_json(&s.ty, w))
        }
    };
    if c.verdict == Verdict::Different {
        let besides = if f.returns.len() > 1 { "results" } else { "result" };
        println!("  compared by name: {} values besides the {besides}; the same name is taken to mean the same value", f.shared);
    }
    f.notes.iter().for_each(|n| println!("note: {n}"));
    let at = or_null(c.worst.as_ref().map(|w| format!("{{\"seed\": {}, {}}}", or_null(*seed), cell_json(&of.ty, w))));
    println!(
        "{{\"result\": \"{}\", \"why\": {}, \"value\": {}, \"largest_difference\": {}, \"at\": {at}, \"allowed\": {}, \"same_bits\": {}, \"hidden_cells\": {}, \"first_different\": {first}, \"notes\": {}, {head}}}",
        c.verdict.name(),
        or_null(c.why.as_ref().map(|w| text(w))),
        text(&of.name.to_string()),
        or_null(c.worst.as_ref().map(|w| number(w.difference()))),
        number(c.allowed),
        f.each.iter().all(|e| e.comparison.same_bits),
        f.each.iter().map(|e| e.comparison.hidden).sum::<usize>(),
        list(f.notes.iter().map(|n| text(n))),
    );
    c.verdict == Verdict::Same
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const F64: Rounding = Rounding { tolerance: TOLERANCE, unit: f64::EPSILON / 2.0, asked: false };

    fn verdict(a: &[f64], b: &[f64]) -> (Verdict, Option<String>) {
        let c = compare(&Tensor::new(vec![a.len()], a.to_vec()), &Tensor::new(vec![b.len()], b.to_vec()), F64);
        (c.verdict, c.why)
    }

    /// Whether two orders of the same line are something to say.
    #[test_case("[0 1 2]", "[2 1 0]" => 1; "another order")]
    #[test_case("[0 1 2]", "any" => 1; "one that is not promised")]
    #[test_case("[0 1 2]", "[0 1 2]" => 0; "the same")]
    #[test_case("[0 1]", "any" => 0; "two add in only one way")]
    fn orders_that_are_different(a: &str, b: &str) -> usize {
        let text = |order: &str| format!("topology\n  level chip device\n  level node = chip × 3  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{h:6/chip}} f64\n  chip:m1: matmul x[h/chip], x[h/chip] contract=h → p : {{}} f64 +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce p group=chip op=sum order={order} → y : {{}} f64 ^  after(chip:m1)\n  return y\n");
        orders([("a", &text(a)), ("b", &text(b))]).unwrap().len()
    }

    /// `x` has the type `bf16` here. The rest is computed in `f64`.
    #[test_case("copy x[t, h] → y : {t:4, h:4} bf16 ^ in scratch" => TOLERANCE; "copy")]
    #[test_case("select x[t, h] axis=t index=1 → y : {h:4} bf16 ^" => TOLERANCE; "select")]
    #[test_case("cut x[t, h] t→a:2 from=1 → y : {a:2, h:4} bf16 ^" => TOLERANCE; "cut")]
    #[test_case("unflatten x[t, h] t→a:2,b:2 → y : {a:2, b:2, h:4} bf16 ^" => TOLERANCE; "unflatten")]
    #[test_case("lookup x[t, h], i[q] axis=t → y : {q:3, h:4} bf16 ^" => TOLERANCE; "lookup")]
    #[test_case("silu x[t, h] → y : {t:4, h:4} bf16 ^" => TOLERANCE.powf(8.0 / 53.0); "a function is computed")]
    #[test_case("convert w[t] → y : {t:4} bf16 ^" => TOLERANCE.powf(8.0 / 53.0); "a conversion rounds")]
    fn only_what_is_computed_needs_room(line: &str) -> f64 {
        let text = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  memory dram of chip  dram size=1GiB
  memory scratch of chip  scratchpad size=1MiB  from dram

program
  chip:ld1: load x ← ext → x : {{t:4, h:4}} bf16 ^
  chip:ld2: load i ← ext → i : {{q:3}} i32 ^
  chip:ld3: load w ← ext → w : {{t:4}} f64 ^
  chip:e1: {line}  after(chip:ld1, chip:ld2, chip:ld3)
  chip:e2: add w[t], w[t] → z : {{t:4}} f64 ^  after(chip:ld3)
  return z
");
        let name = std::thread::current().name().unwrap().replace("::", "-");
        let work = Work::new(&name).unwrap();
        let g = Given::split(&name, &text, &work.path("parts")).unwrap_or_else(|e| panic!("{e}\n{text}"));
        Rounding::of([&g, &g], None).tolerance
    }

    /// Of two results, one of whole numbers, each has its own tolerance.
    #[test_case("{t:4} i32", false => 0.0; "whole numbers")]
    #[test_case("{t:4} f64", false => TOLERANCE; "others")]
    #[test_case("{t:4} i32", true => TOLERANCE; "whole numbers, and somebody asked for a tolerance")]
    fn each_result_by_itself(ty: &str, asked: bool) -> f64 {
        Rounding { asked, ..F64 }.within(&ty.parse().unwrap()).tolerance
    }

    #[test]
    fn rounding_is_the_same_and_more_is_not() {
        assert_eq!(verdict(&[1.0, -2.0], &[1.0 + 1e-15, -2.0]), (Verdict::Same, None));
        assert_eq!(verdict(&[1.0, -2.0], &[1.0 + 1e-9, -2.0]), (Verdict::Different, None));
        let c = compare(&Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]), &Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.5, 4.1]), F64);
        assert_eq!(c.worst, Some(Cell { at: vec![1, 0], reference: 3.0, changed: 3.5 }));
        assert_eq!(c.allowed, 4e-10);
    }

    #[test]
    fn what_looks_the_same_but_proves_nothing_does_not_pass() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        for (a, b, why) in [
            (&[0.0, 0.0][..], &[0.0, -0.0][..], "every cell of the result is 0"),
            (&[3.0, 3.0], &[3.0, 3.0], "every cell of the result is 3"),
            (&[1.0, nan], &[1.0, nan], "both results have NaN at the same place, [1]"),
            (&[inf, 1.0], &[inf, 1.0], "both results have inf at the same place, [0]"),
            (&[], &[], "no cells"),
            // the second cell is completely wrong, but tiny next to the first
            (&[1e12, 1.0], &[1e12, 2.0], "1 of 2 cells are only within the tolerance because"),
        ] {
            let (v, found) = verdict(a, b);
            assert!(v == Verdict::NothingProven && found.as_ref().is_some_and(|w| w.contains(why)), "{a:?}: {v:?} {found:?}");
        }
        assert_eq!(verdict(&[2.0], &[2.0]).0, Verdict::Same);
    }

    #[test]
    fn a_number_that_is_not_finite_on_one_side_is_a_difference() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        for (a, b) in [([1.0, 2.0], [1.0, nan]), ([1.0, nan], [1.0, 2.0]), ([1.0, inf], [1.0, -inf]), ([1.0, inf], [1.0, 2.0]), ([nan, 1.0], [nan, 2.0]), ([0.0, 0.0], [0.0, 1e-300])] {
            assert_eq!(verdict(&a, &b).0, Verdict::Different, "{a:?} {b:?}");
        }
    }

    #[test]
    fn a_few_hidden_cells_are_counted() {
        let (mut a, mut b) = (vec![1.0; 1000], vec![1.0; 1000]);
        (a[0], b[0], a[1]) = (1e-12, -3e-12, 2.0);
        b[1] = 2.0;
        let hidden = |a: &[f64], b: &[f64]| {
            let c = compare(&Tensor::new(vec![1000], a.to_vec()), &Tensor::new(vec![1000], b.to_vec()), F64);
            (c.verdict, c.hidden)
        };
        assert_eq!(hidden(&a, &b), (Verdict::Same, 1));
        // so little is only the rounding of the cells around
        (a[0], b[0]) = (1e-17, -3e-17);
        assert_eq!(hidden(&a, &b), (Verdict::Same, 0));
    }
}
