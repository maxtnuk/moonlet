//! `moonlet follow`.

use crate::bundle::compiled_first;
use crate::error::Error;
use crate::trial::format;
use super::args::{Args, Opt};
use super::{sound, Command};
use crate::{or_print, read};
use moonlet::{at_entry, without_entry, System};
use moonlet_device::Parts;
use moonlet_follow::{follow, inputs, Answer, Finding, Input};
use moonlet_runtime::{npy, whole_shape, Inputs, Tensor};
use std::cell::OnceCell;
use std::collections::BTreeSet;
use std::path::Path;

/// The end of the names of the logs: `rank0.log`.
const LOG: &str = ".log";

pub struct Follow;

impl Command for Follow {
    fn name(&self) -> &'static str {
        "follow"
    }
    fn about(&self) -> &'static str {
        "whether a run in PyTorch did what a plan says"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<plan> <folder with logs> [--inputs <folder>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::value("--inputs", "folder", "the whole inputs, as .npy files: also compares the cells")] }
    }
    fn more(&self) -> &'static str {
        "\
The answer is matches, different, looks equal or unclear, and which rank does something else at which line of its source.
The logs are written by moonlet.torch of the Python package. The exit code is 0 only for matches without a condition, which needs --inputs."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [file, folder] = a.files(["plan", "folder with logs"])?;
        compiled_first(self.name(), a, file, true)?;
        let text = read(file)?;
        let Some(system) = or_print(System::parse(file, &text).map_err(Error::from)) else { return Ok(false) };
        if !sound(file, &system)? {
            return Ok(false);
        }
        let (logs, known) = (logs(Path::new(folder))?, moonlet::ops::known());
        let mut answer = follow(&system, &logs, &known);
        let whole = a.get("--inputs").map(Path::new);
        let named = if answer.is_ok() { inputs(&system, &logs, &known).expect("they were followed") } else { vec![] };
        if let (Some(whole), Ok(before)) = (whole, &mut answer) {
            let whole = Whole { folder: whole, file, text: &text, parts: OnceCell::new() };
            let wrong = named.iter().map(|i| cells(i, &whole, Path::new(folder))).filter_map(Result::transpose).collect::<Result<Vec<_>, _>>()?;
            *before = with(std::mem::replace(before, Answer::Matches(vec![])), wrong);
        }
        let all = |found: Vec<Finding>| found.iter().map(|f| f.to_string()).collect::<Vec<_>>();
        let note = |n: &String| format!("note: {n}");
        let taken = if whole.is_none() { taken(&named) } else { None };
        let (first, says): (String, Vec<String>) = match answer {
            Ok(answer @ (Answer::Matches(_) | Answer::MatchesIf(..))) => {
                let (functions, notes) = match answer {
                    Answer::MatchesIf(functions, notes) => (functions, notes),
                    Answer::Matches(notes) => (vec![], notes),
                    _ => unreachable!("it is one of these"),
                };
                let (inputs, how) = match (whole, &taken) {
                    (Some(_), _) => (None, None),
                    // nothing to compare
                    _ if named.is_empty() => (None, None),
                    (None, None) => (Some("the inputs have the cells that the run says"), Some(COMPARE.to_string())),
                    (None, Some(_)) => (Some("the inputs have the cells that the plan says"), taken.clone()),
                };
                let conditions: Vec<String> = inputs.map(String::from).into_iter().chain(functions).collect();
                let first = if conditions.is_empty() { MATCHES.into() } else { format!("{MATCHES}, if {}", conditions.join(", and ")) };
                (first, how.iter().chain(&notes).map(note).collect())
            }
            Ok(Answer::Different(found)) => ("different".into(), all(found)),
            Ok(Answer::LooksEqual(found)) => {
                let first = "looks equal, for a few random inputs, which is no proof: a very small eps would not show";
                (first.into(), all(found).into_iter().chain(taken.iter().map(note)).collect())
            }
            Ok(Answer::Unclear(found)) => ("unclear".into(), all(found)),
            Err(e) => ("unclear".into(), vec![e.to_string()]),
        };
        println!("{first}");
        says.iter().for_each(|s| println!("  {s}"));
        Ok(first == MATCHES)
    }
}

/// The only answer with exit code 0. With a condition, a rank that cut the wrong piece of a weight would pass.
const MATCHES: &str = "matches";

/// What is said if the log has a place for every piece.
const COMPARE: &str = "the log says which cells each rank should have, and not what is in them. --inputs compares them";

/// So many inputs are named in the note.
const NAMED: usize = 5;

/// What is said if the log leaves open which cells some of the inputs have.
fn taken(inputs: &[Input]) -> Option<String> {
    let open: BTreeSet<&str> = inputs.iter().filter(|i| !i.said).map(|i| i.name.as_str()).collect();
    let more = if open.len() > NAMED { format!(" and {} more", open.len() - NAMED) } else { String::new() };
    let names = open.iter().take(NAMED).copied().collect::<Vec<_>>().join(", ");
    (!open.is_empty()).then(|| format!("the run does not say which cells of {names}{more} each rank has, and they are taken for those of the plan. --inputs compares them"))
}

/// An answer, with what was found about the cells of the inputs.
fn with(answer: Answer, cells: Vec<Finding>) -> Answer {
    let before = match answer {
        Answer::Matches(_) | Answer::MatchesIf(..) if !cells.is_empty() => vec![],
        Answer::LooksEqual(found) if !cells.is_empty() => found,
        Answer::Different(found) | Answer::Unclear(found) => found,
        matches => return matches,
    };
    // what is sure comes first
    let (sure, unsure): (Vec<_>, Vec<_>) = cells.into_iter().chain(before).partition(|f| f.sure);
    let different = !sure.is_empty();
    let all = [sure, unsure].concat();
    if different { Answer::Different(all) } else { Answer::Unclear(all) }
}

/// The files of the whole inputs.
struct Whole<'a> {
    folder: &'a Path,
    /// The name and the text of the system.
    file: &'a str,
    text: &'a str,
    /// Its programs, once a file needs them.
    parts: OnceCell<Parts>,
}

impl Whole<'_> {
    /// The shape of the file of an input. As for `moonlet run`, it can have the padding that the program gives it, if that is 0.
    fn shape(&self, i: &Input) -> Result<Vec<usize>, Error> {
        // `whole_shape` counts the padding of a piece that has some
        let shape: Vec<usize> = i.whole.axes.iter().map(|a| a.size.actual()).zip(whole_shape(&i.whole)?).map(|(n, all)| n.unwrap_or(all)).collect();
        if npy::shape(&Inputs::file(self.folder, &i.source))? == shape {
            return Ok(shape);
        }
        let parts = match self.parts.get() {
            Some(parts) => parts,
            None => {
                let files = moonlet_split::split(self.text).map_err(Error::file(self.file))?;
                let read = Parts::read(self.file, &files)?;
                self.parts.get_or_init(|| read)
            }
        };
        Ok(Inputs::shape(self.folder, &i.source, &shape, parts.padded().get(&i.source).map(whole_shape).transpose()?.as_deref(), &format(&i.ty)?)?)
    }
}

/// Compares the cells that a rank had with those of the file of the whole input. They must be equal, also in the last digit.
fn cells(i: &Input, whole: &Whole, logs: &Path) -> Result<Option<Finding>, Error> {
    let finding = |sure, text| Ok(Some(Finding { sure, ranks: vec![i.rank], place: String::new(), text }));
    let had = logs.join(format!("rank{}.{}.npy", i.rank, i.name));
    if !had.exists() {
        return finding(false, format!("did not write the cells of {}. Log(folder, cells=True) does that", i.name));
    }
    let format = format(&i.ty)?;
    let sizes: Vec<usize> = i.block.iter().map(|r| r.len()).collect();
    let shape: Vec<usize> = i.order.iter().map(|axes| axes.iter().map(|k| sizes[*k]).product()).collect();
    let had = npy::read(&had, &shape, &format)?;
    let file = Inputs::file(whole.folder, &i.source);
    // what is after the end of the file is padding
    let all = whole.shape(i)?;
    let mut own = i.block.iter().cloned();
    let block = (0..i.whole.axes.len()).map(|k| if i.entry.iter().any(|e| e.0 == k) { 0..1 } else { own.next().expect("the others are those of the value") }).collect();
    // an axis of an entry has one cell, which changes nothing in the order of the others
    let there: Vec<_> = at_entry(block, &i.entry).iter().zip(&all).map(|(r, n)| r.start.min(*n)..r.end.min(*n)).collect();
    let mut want = Tensor::full(sizes.clone(), 0.0);
    if there.iter().all(|r| !r.is_empty()) {
        want.put(&vec![0; sizes.len()], &npy::read_block(&file, &all, &there, &format)?.reshaped(without_entry(&there.iter().map(|r| r.len()).collect::<Vec<_>>(), &i.entry)));
    }
    let had = in_order(had.data(), &i.order.concat(), &sizes);
    let differ: Vec<usize> = (0..had.len()).filter(|k| had[*k] != want.data()[*k] && !(had[*k].is_nan() && want.data()[*k].is_nan())).collect();
    let Some(first) = differ.first() else { return Ok(None) };
    let mut rest = *first;
    let mut at: Vec<String> = i.block.iter().zip(&i.ty.axes).rev().map(|(r, a)| {
        let k = rest % r.len();
        rest /= r.len();
        format!("{} {}", a.name, r.start + k)
    }).collect();
    at.reverse();
    let text = format!("{} of {} cells of {} are not those of {}: at [{}] {} and not {}", differ.len(), had.len(), i.name, file.display(), at.join(", "), had[*first], want.data()[*first]);
    finding(true, text)
}

/// The cells of a tensor in the order of axes that has these `sizes`; `order` says in which order the tensor has them.
fn in_order(x: &[f64], order: &[usize], sizes: &[usize]) -> Vec<f64> {
    let mut steps = vec![0; sizes.len()];
    let mut step = 1;
    for k in order.iter().rev() {
        steps[*k] = step;
        step *= sizes[*k];
    }
    (0..x.len()).map(|cell| {
        let (mut rest, mut from) = (cell, 0);
        for (n, step) in sizes.iter().zip(&steps).rev() {
            from += rest % n * step;
            rest /= n;
        }
        x[from]
    }).collect()
}

/// Name and text of every log in a folder.
fn logs(folder: &Path) -> Result<Vec<(String, String)>, Error> {
    let mut all = vec![];
    for entry in std::fs::read_dir(folder).map_err(Error::io(folder))? {
        let path = entry.map_err(Error::io(folder))?.path();
        if path.to_string_lossy().ends_with(LOG) {
            all.push((path.display().to_string(), read(&path)?));
        }
    }
    if all.is_empty() { Err(Error::NoLogs { folder: folder.into() }) } else { Ok(all) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_in_another_order() {
        let x = [0., 1., 2., 3., 4., 5.];
        assert_eq!(in_order(&x, &[0, 1], &[3, 2]), x);
        assert_eq!(in_order(&x, &[1, 0], &[2, 3]), [0., 2., 4., 1., 3., 5.]);
        // 2 × 1 × 3 cells, whose axes are the last, the first and the second
        assert_eq!(in_order(&x, &[2, 0, 1], &[1, 3, 2]), [0., 3., 1., 4., 2., 5.]);
    }

    #[test]
    fn what_is_said_together() {
        let f = |sure, text: &str| Finding { sure, ranks: vec![0], place: String::new(), text: text.into() };
        assert_eq!(with(Answer::Matches(vec!["n".into()]), vec![]), Answer::Matches(vec!["n".into()]));
        assert_eq!(with(Answer::Matches(vec![]), vec![f(false, "a")]), Answer::Unclear(vec![f(false, "a")]));
        assert_eq!(with(Answer::Unclear(vec![f(false, "a")]), vec![f(true, "b")]), Answer::Different(vec![f(true, "b"), f(false, "a")]));
        let equal = || Answer::LooksEqual(vec![f(false, "a")]);
        assert_eq!(with(equal(), vec![]), equal());
        assert_eq!(with(equal(), vec![f(false, "b")]), Answer::Unclear(vec![f(false, "b"), f(false, "a")]));
        assert_eq!(with(equal(), vec![f(true, "b")]), Answer::Different(vec![f(true, "b"), f(false, "a")]));
        assert_eq!(with(Answer::Different(vec![f(true, "a")]), vec![f(false, "b")]), Answer::Different(vec![f(true, "a"), f(false, "b")]));
    }
}
