//! `moonlet same` with two systems: whether a changed system still computes the values of a reference.

use crate::error::Error;
use crate::say::{say, Say};
use crate::trial::{format, whole, Given, Inputs, Work};
use cells::{Comparison, Rounding, Verdict};
use moonlet::{counted, ReduceOrder, SystemFile, Value};
use moonlet_cpu::Cpu;
use moonlet_device::{Start, Tensor};
use moonlet_runtime::npy;
use moonlet_utils::json::{list, number, or_null, text};
use values::Suspect;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

mod cells;
mod values;

pub use values::{Keep, VALUES};

struct Pair {
    /// The number of the set, and its seed if it has one.
    set: usize,
    seed: Option<u64>,
    /// The number of the value in `return`.
    result: usize,
    comparison: Comparison,
}

struct Found {
    each: Vec<Pair>,
    returns: Vec<Value>,
    suspect: Option<Suspect>,
    /// How many values were compared by name. The results do not count.
    shared: usize,
    notes: Vec<String>,
    tolerance: f64,
    say: Say,
}

impl Found {
    /// `true` if the results look equal.
    fn report(&self, head: &str) -> bool {
        self.each.iter().for_each(|p| self.print_pair(p));
        // the worst verdict, and of those the one that is furthest off
        let part = |c: &Comparison| c.worst.as_ref().map_or(0.0, |w| if w.difference() == 0.0 { 0.0 } else { w.difference() / c.allowed });
        let last = self.each.iter().max_by(|a, b| a.comparison.verdict.cmp(&b.comparison.verdict).then(part(&a.comparison).total_cmp(&part(&b.comparison))));
        let last = last.expect("there is at least one set of inputs");
        self.suspect.iter().for_each(|s| print_suspect(self.say, s));
        if last.comparison.verdict == Verdict::Different {
            let besides = if self.returns.len() > 1 { "results" } else { "result" };
            say!(self.say, "  compared by name: {} besides the {besides}; the same name is taken to mean the same value", counted(self.shared, "value"));
        }
        if self.each.len() > 1 {
            self.print_all(last);
        }
        self.notes.iter().for_each(|n| say!(self.say, "note: {n}"));
        self.say.json(|| self.json(last, head));
        last.comparison.verdict == Verdict::LooksEqual
    }

    fn print_pair(&self, Pair { seed, result, comparison: c, .. }: &Pair) {
        let of = &self.returns[*result];
        let seed = seed.map_or(String::new(), |s| format!("seed {s}: "));
        let name = if self.returns.len() > 1 { format!("{}: ", of.name) } else { String::new() };
        say!(self.say, "{seed}{name}{}", c.verdict.name());
        if let Some(why) = &c.why {
            say!(self.say, "  {why}");
        }
        if let Some(w) = &c.worst {
            let bits = if c.same_bits { ", all bits are equal" } else { "" };
            say!(self.say, "  largest difference {:?} at {}: reference {}, changed {}; allowed {:?}{bits}", w.difference(), w.name(&of.name, &of.ty), w.reference, w.changed, c.allowed);
        }
        if c.hidden > 0 && c.verdict == Verdict::LooksEqual {
            say!(self.say, "  {} cells are off by more than the tolerance of their own size, and only within that of the largest cell", c.hidden);
        }
    }

    /// The answer for all sets of inputs and all results, of which `worst` is the one that is furthest off.
    fn print_all(&self, worst: &Pair) {
        let c = &worst.comparison;
        let at = match &c.worst {
            _ if self.each.iter().all(|e| e.comparison.same_bits) => ", all bits are equal".to_string(),
            Some(w) => {
                let of = &self.returns[worst.result];
                let seed = worst.seed.map_or(String::new(), |s| format!(" with seed {s}"));
                format!(", furthest off{seed}: {:?} at {}; allowed {:?}", w.difference(), w.name(&of.name, &of.ty), c.allowed)
            }
            None => String::new(),
        };
        say!(self.say, "together: {}{at}", c.verdict.name());
    }

    fn json(&self, Pair { seed, result, comparison: c, .. }: &Pair, head: &str) -> String {
        let of = &self.returns[*result];
        let at = or_null(c.worst.as_ref().map(|w| format!("{{\"seed\": {}, {}}}", or_null(*seed), w.json(&of.ty))));
        let first = or_null(self.suspect.as_ref().map(|s| {
            format!("{{\"value\": {}, \"reference_by\": {}, \"changed_by\": {}, {}}}", text(&s.name), text(&s.by[0]), text(&s.by[1]), s.worst().json(&s.ty))
        }));
        format!(
            "{{\"result\": \"{}\", \"why\": {}, \"value\": {}, \"largest_difference\": {}, \"at\": {at}, \"allowed\": {}, \"same_bits\": {}, \"hidden_cells\": {}, \"first_different\": {first}, \"notes\": {}, {head}}}",
            c.verdict.name(),
            or_null(c.why.as_ref().map(|w| text(w))),
            text(&of.name.to_string()),
            or_null(c.worst.as_ref().map(|w| number(w.difference()))),
            number(c.allowed),
            self.each.iter().all(|e| e.comparison.same_bits),
            self.each.iter().map(|e| e.comparison.hidden).sum::<usize>(),
            list(self.notes.iter().map(|n| text(n))),
        )
    }
}

fn print_suspect(say: Say, s: &Suspect) {
    say!(say, "first value of the same name that differs: {}, made by {} in the reference and {} in the changed file", s.name, s.by[0], s.by[1]);
    say!(say, "  largest difference {:?} at {}; allowed {:?}", s.worst().difference(), s.worst().name(&s.name, &s.ty), s.comparison.allowed);
}

/// `true` if the results look equal. An error is a file that cannot be read.
pub fn run(files: [&str; 2], inputs: &Inputs, tolerance: Option<f64>, say: Say) -> Result<bool, Error> {
    let read = |f: &str| std::fs::read_to_string(f).map_err(Error::io(f));
    let texts = [read(files[0])?, read(files[1])?];
    let seeds = match inputs {
        Inputs::Seeds(s) => s.clone(),
        Inputs::Folder(_) => vec![],
    };
    let head = |tolerance: Option<f64>| format!("\"tolerance\": {}, \"seeds\": {}", or_null(tolerance.map(number)), list(seeds.iter().map(|s| s.to_string())));
    match Sides::new(files, &texts, tolerance).and_then(|sides| sides.compare(inputs, say)) {
        Err(why) => {
            say!(say, "not compared: {why}");
            say.json(|| format!("{{\"result\": \"not compared\", \"why\": {}, {}}}", text(&why.to_string()), head(tolerance)));
            Ok(false)
        }
        Ok(found) => Ok(found.report(&head(Some(found.tolerance)))),
    }
}

/// The two systems: first the reference, then the changed one.
struct Sides<'a> {
    files: [&'a str; 2],
    texts: &'a [String; 2],
    given: [Given; 2],
    work: Work,
    rounding: Rounding,
}

impl<'a> Sides<'a> {
    /// `asked` is the tolerance that somebody asked for.
    fn new(files: [&'a str; 2], texts: &'a [String; 2], asked: Option<f64>) -> Result<Sides<'a>, Error> {
        let work = Work::new("compare")?;
        let reference = Given::split(files[0], &texts[0], &work.path("reference"))?;
        let changed = Given::split(files[1], &texts[1], &work.path("changed"))?;
        let rounding = Rounding::of([&reference, &changed], asked);
        let sides = Sides { files, texts, given: [reference, changed], work, rounding };
        sides.comparable()?;
        Ok(sides)
    }

    /// An error if the inputs are not the same, or the kinds of the results.
    fn comparable(&self) -> Result<(), Error> {
        let [reference, changed] = &self.given;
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

    /// `side` is 0 for the reference and 1 for the changed file.
    fn values(&self, side: usize) -> PathBuf {
        self.work.path(&format!("values-{side}"))
    }

    /// `notes` gets what to know about inputs that show little.
    fn sets(&self, inputs: &Inputs, notes: &mut Vec<String>) -> Result<Vec<(Option<u64>, PathBuf)>, Error> {
        let [reference, changed] = &self.given;
        let seeds = match inputs {
            Inputs::Folder(f) => {
                let padded = reference.parts.padded();
                for (name, ty) in &reference.inputs {
                    let (whole, format, padded) = (moonlet_runtime::whole_shape(ty)?, format(ty)?, padded.get(name).map(moonlet_runtime::whole_shape).transpose()?.map(moonlet_runtime::Padded::all));
                    let shape = moonlet_runtime::Inputs::shape(f, name, &whole, padded.as_ref(), &format)?;
                    let x = npy::read(&moonlet_runtime::Inputs::file(f, name), &shape, &format)?.block(&whole.iter().map(|n| 0..*n).collect::<Vec<_>>());
                    if x.data().len() > 1 && x.data().iter().all(|c| c.to_bits() == x.data()[0].to_bits()) {
                        notes.push(format!("every cell of the input {name} is {}, so cells taken from the wrong place would not show", x.data()[0]));
                    }
                }
                return Ok(vec![(None, f.clone())]);
            }
            Inputs::Seeds(seeds) => seeds,
        };
        // a row number that both systems can read, also if only one of them uses the input as ids
        let mut ids = reference.ids.clone();
        for (name, other) in &changed.ids {
            ids.entry(name.clone()).and_modify(|n| *n = n.and(*other)).or_insert(*other);
        }
        let set = |s: &u64| {
            let folder = self.work.path(&format!("inputs-{s}"));
            reference.random(*s, &ids, &folder).map(|_| (Some(*s), folder))
        };
        seeds.iter().map(set).collect()
    }

    /// The results of both systems for set number `set`, whose inputs are in a folder. With `keep`, the devices write all values that they make.
    fn results(&self, set: usize, inputs: &Path, keep: bool) -> Result<[Vec<Tensor>; 2], Error> {
        let names = ["the reference", "the changed file"];
        let one = |k: usize| {
            let values = self.values(k);
            let more = if keep { vec![VALUES.to_string(), values.to_str().ok_or(Error::NotUnicode)?.to_string()] } else { vec![] };
            let folders = self.work.folders(inputs, &format!("out-{k}-{set}-{keep}"));
            let run = self.given[k].parts.run_all_with(&self.given[k].dir, &folders, &Cpu, |_| Start::Myself(more.clone()), |_| ());
            run.map_err(|e| Error::DidNotRun { which: names[k], error: Box::new(e.into()) })
        };
        Ok([one(0)?, one(1)?])
    }

    fn compare(&self, inputs: &Inputs, say: Say) -> Result<Found, Error> {
        let mut notes = vec![];
        if self.texts[0] == self.texts[1] {
            notes.push("the two files are the same text, so this only shows that a run can be repeated".to_string());
        }
        let sets = self.sets(inputs, &mut notes)?;
        let [reference, changed] = &self.given;
        moonlet_device::Planned::say_imitated(reference.parts.devices.iter().chain(&changed.parts.devices));
        let mut each = vec![];
        for (k, (seed, inputs)) in sets.iter().enumerate() {
            let [a, b] = self.results(k, inputs, false)?;
            for (result, (v, (a, b))) in reference.parts.returns.iter().zip(a.iter().zip(&b)).enumerate() {
                each.push(Pair { set: k, seed: *seed, result, comparison: self.rounding.within(&v.ty).compare(a, b) });
            }
        }
        if each.iter().any(|e| !e.comparison.same_bits) {
            notes.extend(orders([(self.files[0], &self.texts[0]), (self.files[1], &self.texts[1])])?);
        }
        let mut found = Found { each, returns: reference.parts.returns.clone(), suspect: None, shared: 0, notes, tolerance: self.rounding.tolerance, say };
        if let Some(k) = found.each.iter().find(|e| e.comparison.verdict == Verdict::Different).map(|e| e.set) {
            // the same run again, which gives the same bits, and now the devices keep all values
            self.results(k, &sets[k].1, true)?;
            (found.suspect, found.shared) = self.suspect()?;
        }
        Ok(found)
    }
}

/// Orders of one sum that differ between the files explain last digits.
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
        let text = |order: &str| format!(r#"topology
  level chip device
  level node = chip × 3  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{h:6/chip}} f64
  chip:m1: matmul x[h/chip], x[h/chip] contract=h → p : {{}} f64 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce p group=chip op=sum order={order} → y : {{}} f64 ^  after(chip:m1)
  return y
"#);
        orders([("a", &text(a)), ("b", &text(b))]).unwrap().len()
    }
}
