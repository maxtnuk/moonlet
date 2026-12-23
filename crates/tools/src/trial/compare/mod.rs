//! `moonlet compare`: whether a changed system still computes the values of a reference.

use crate::error::Error;
use crate::trial::{folders, format, whole, Given, Inputs, Work};
use cells::{compare, Cell, Comparison, Rounding, Verdict};
use moonlet::{ReduceOrder, SystemFile, Type, Value};
use moonlet_cpu::Cpu;
use moonlet_device::{Start, Tensor};
use moonlet_runtime::npy;
use moonlet_utils::json::{list, number, or_null, text};
use values::{suspect, values, Suspect};
use std::collections::BTreeMap;
use std::path::Path;

mod cells;
mod values;

pub use values::{Keep, VALUES};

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
                    all.insert(p.at_in(s.name()).to_string(), o.clone());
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

    /// Whether two orders of the same line are something to say.
    #[test_case("[0 1 2]", "[2 1 0]" => 1; "another order")]
    #[test_case("[0 1 2]", "any" => 1; "one that is not promised")]
    #[test_case("[0 1 2]", "[0 1 2]" => 0; "the same")]
    #[test_case("[0 1]", "any" => 0; "two add in only one way")]
    fn orders_that_are_different(a: &str, b: &str) -> usize {
        let text = |order: &str| format!("topology\n  level chip device\n  level node = chip × 3  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{h:6/chip}} f64\n  chip:m1: matmul x[h/chip], x[h/chip] contract=h → p : {{}} f64 +chip  after(chip:ld1)\n  nvswitch:ar1: all_reduce p group=chip op=sum order={order} → y : {{}} f64 ^  after(chip:m1)\n  return y\n");
        orders([("a", &text(a)), ("b", &text(b))]).unwrap().len()
    }
}
